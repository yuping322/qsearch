"""
种子-数据池字段适配工具

v3.0: 解决"small_scale 只有 OHLCV 但默认 seeds 含 pe/pb/roe/industry"导致
176 次 evaluate_formula 全失败的核心问题。

核心思想:
  - 加载一次 data → 知道 available_fields
  - 过滤所有传入的 seeds（来自 runner 默认、theme seed_hints、zoo few-shot）
  - 缺失字段的 seed 被静默跳过（不阻断主流程）
"""

import logging
import re
from typing import Iterable, List, Optional

import pandas as pd

from qsearch.core.operators import ALL_OPS
from qsearch.core.field_registry import TUSHARE_FIELDS

logger = logging.getLogger(__name__)

# MCTS 可以容忍更小的池子(3 只股票即可维持 portfolio 树),
# GA 需要 >=30 只以稳定 IC 估计. is_pool_actionable 默认用 GA 阈值,
# 调用方可通过 min_stocks/min_dates 参数覆盖.
MCTS_MIN_STOCKS = 10
MCTS_MIN_DATES = 30
GA_MIN_STOCKS = 30
GA_MIN_DATES = 60

# P0.3: pools that are too small for stable IC estimation on the real GA
# population, but useful for end-to-end smoke tests / LLM-only path.
# For these pools the pool-size-aware threshold drops to
# ``max(2, n_stocks // 2)`` so the pipeline does not silently skip them
# and the operator can see "ran but insufficient" rather than "never ran".
# For all other pools the strict GA_MIN_STOCKS / GA_MIN_DATES are kept.
_POOL_AWARE_THRESHOLD_POOLS = frozenset({"small_scale", "test", "smoke"})


def pool_size_aware_min_stocks(pool: str, n_stocks: int, base: int = GA_MIN_STOCKS) -> int:
    """Return a min_stocks threshold appropriate for ``pool``.

    For pools in ``_POOL_AWARE_THRESHOLD_POOLS`` (test/smoke pools), the
    threshold is relaxed to ``max(2, n_stocks // 2)`` so that 5-stock
    test pools do not get silently filtered out by the production 30-stock
    floor. The strict 30-stock floor is still applied to all production
    pools (csi500, csi1000, csi2000, hs300, sz50, etc.) — small
    universes like sz50 (50) are large enough to satisfy the strict
    floor in practice.

    The point is not to lower the bar on production IC estimation — it
    is to surface the skip reason instead of masking it.
    """
    if pool in _POOL_AWARE_THRESHOLD_POOLS and n_stocks > 0:
        return max(2, n_stocks // 2)
    return base


def pool_size_aware_min_dates(pool: str, n_dates: int, base: int = GA_MIN_DATES) -> int:
    """Date counterpart of :func:`pool_size_aware_min_stocks`. Same rules."""
    if pool in _POOL_AWARE_THRESHOLD_POOLS and n_dates > 0:
        return max(20, n_dates // 2)
    return base


# 已知 fundamental 字段（小池 OHLCV 没有）
# v3.3 P0: 扩展到 30+ 字段, 覆盖 data/fundamentals/{stock}.parquet 中所有基本面列
# (tushare 风格 + user-facing 名都收, 因为 provider._load_fundamental_cache
#  通过 alias 副本同时保留两种命名, seed 公式可按任意风格引用)
FUNDAMENTAL_FIELDS = {
    # 估值
    "pe", "pe_static", "pe_ttm", "pb", "pb_lf", "ps", "ps_static",
    # 盈利/质量 (tushare 风格 — parquet 原列名)
    "roe", "roa", "roe_waa",
    "eps", "eps_ttm", "dt_eps", "bps", "nav",
    "revenue", "net_profit",
    "netprofit_margin", "grossprofit_margin", "np_margin", "gp_margin",
    # 增长
    "netprofit_yoy", "equity_yoy", "assets_yoy", "dt_netprofit_yoy",
    "yoy_ni", "yoy_equity", "yoy_asset", "yoy_pni",
    # 财务结构
    "current_ratio", "debt_to_assets", "debt_ratio",
    "assets_to_eqt", "equity_multiplier",
    "assets_turn", "inv_turn", "asset_turnover", "inv_turnover",
    # 现金流
    "ocfps", "ocf_to_profit", "cfo_to_np",
    "roic",
    # 行业
    "industry",
} | set(TUSHARE_FIELDS)

# v3.2 BUG-FIX: FieldGuard 之前误把参数占位符 W1/W2/W3/W4 当成"缺失字段",
# 导致 LLM 生成的 80%+ 公式被丢弃。W 开头后接数字是参数扫描时的占位符,
# 后续会被 _parameter_sweep 替换为具体窗口值, 不应当作字段校验。
# v3.2.1 BUG-FIX (defensive): 同时支持小写 w1/w2/... (某些生成器用小写),
# 上层 _extract_fields 内部会 formula.lower() 一次, 但若未来直接传 uppercase
# 公式 (例如部分 LLM 提示模板混用 W1/w1), 这里兜底同时收两个 case.
PARAMETER_PLACEHOLDERS = {
    "w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9", "w10",
    "W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "W10",
    "p1", "p2", "p3", "p4", "p5",
    "P1", "P2", "P3", "P4", "P5",
}

# 数值常量(非字段)
NUMERIC_CONSTANTS = {"e", "pi"}


def _extract_fields(formula: str) -> set[str]:
    """从公式中提取所有引用的字段名（简单正则）

    示例:
      "rank(-1*pe/ts_mean(pe,60))" → {"pe"}
      "indneutralize(rank(roe), industry)" → {"roe"}
      "rank(close / open)" → {"close", "open"}

    v3.1 修复: 之前错误地把 close/open/high/low/volume/returns 等字段名加到了
    operators 集合里，导致 _extract_fields("close") 返回空集，整个字段过滤
    失效。现在 operators 只包含真正的算子/函数名。

    v3.2 修复: 排除 W1/W2/W3 等参数占位符, 这些是 MCTS 参数扫描时的占位符,
    后续会被替换为具体窗口值, 不应当作字段缺失校验。

    v3.3 修复: 将基础 OHLCV 字段 + industry 类别标识也视为 "始终可用",
    排除在返回的字段集合之外 (它们是 operators/special keywords,
    不是用户必须提供的 fundamental 字段)。

    v4.2 修复: 从 operators 排除集中移除 OHLCV/industry 等数据字段。_extract_fields
    应当返回公式中出现的所有字段名，由调用方（filter_seeds_for_fields 等）处理可用性过滤。
    """
    # 提取所有标识符（含字母下划线的 token）
    tokens = set(re.findall(r"\b[a-z_][a-z0-9_]*\b", formula.lower()))

    # v4.0 修复: 从算子注册中心 ALL_OPS 获取全部算子名，保持同步。
    # 追加非算子关键词 + 未注册的旧别名，避免误杀。
    # v4.1 修复: ALL_OPS 是大小写敏感的 (含 "Autocorr"/"Kurt"/"Vari" 等首字母大写),
    # 但公式已被 lower() 化, 需要把 ALL_OPS 也转小写再合并, 否则 autocorr(...)
    # 这种合法算子会被误判为缺失字段 (导致 [FieldGuard] skip 噪声)。
    operators = {op.lower() for op in ALL_OPS} | {
        # 非算子关键词（逻辑常量、固定字段）
        "and", "or", "not", "if", "true", "false",
        # 旧别名/未注册函数名 (仍可能出现在 LLM 生成的公式中)
        # 注意: OHLCV 基础字段(close/open/high/low/volume 等)是数据字段,
        # 应当被提取后由调用方根据 available_fields 决定可用性。
        "normalize", "neg", "ifelse",
        "group", "group_mean", "group_median", "indneutralize_adv",
        "ts_decay_linear", "ts_decay_exp", "ts_mean_diff", "ts_quantile",
        "ts_median", "ts_skewness", "ts_kurtosis", "ts_product",
        "ts_wma", "ts_ema", "ts_sma",
    }
    # v3.2 修复: 排除占位符和常量
    excluded = operators | PARAMETER_PLACEHOLDERS | NUMERIC_CONSTANTS
    field_tokens = {t for t in tokens if t not in excluded}

    # 排除纯字母单字符（可能是变量名不是字段）
    field_tokens = {t for t in field_tokens if len(t) > 1}

    return field_tokens


def get_available_fields(evaluator) -> set[str]:
    """从已加载的 evaluator 中获取可用字段集合

    Args:
        evaluator: Evaluator 实例（必须有 _price_df 或 provider）

    Returns:
        集合，如 {"open", "high", "low", "close", "volume", "vwap", "returns"}
        若无法获取则返回空集（不过滤）

    P1.6 (2026-06-05): add per-evaluator LRU cache. The previous
    implementation re-loaded parquet to enumerate columns on every
    call — GA workers call this once per generation (~30 × 20 = 600
    parquet reads per pool, ~30s wasted). Memoize the result on the
    evaluator instance keyed by (universe, start_date, end_date).

    BUG-AUDIT (2026-06-06): the previous cache was a plain dict that
    grew without bound across long pipelines (one entry per unique
    universe/start/end triple). Switched to an OrderedDict with
    explicit LRU eviction (cap = 128 entries) — read-time move-to-end
    and insertion-time eviction of the LRU entry when the cap is hit.
    """
    from collections import OrderedDict
    _P16_CACHE_CAP = 128
    # Cache key derived from the load-bearing parameters
    universe = getattr(evaluator, "universe", "small_scale")
    start_date = getattr(evaluator, "start_date", "2024-01-01")
    end_date = getattr(evaluator, "end_date", "2024-12-31")
    cache_attr = "_p16_fields_cache"
    cache = getattr(evaluator, cache_attr, None)
    if cache is None or not isinstance(cache, OrderedDict):
        cache = OrderedDict()
        try:
            setattr(evaluator, cache_attr, cache)
        except (AttributeError, TypeError):
            pass  # some evaluators don't allow attribute set; fall through
    cache_key = (universe, start_date, end_date)
    if cache_key in cache:
        cache.move_to_end(cache_key)
        return cache[cache_key]

    try:
        if hasattr(evaluator, "_price_df") and evaluator._price_df is not None:
            result = set(evaluator._price_df.columns)
            cache[cache_key] = result
            # Evict LRU entries past the cap
            while len(cache) > _P16_CACHE_CAP:
                cache.popitem(last=False)
            return result
        if hasattr(evaluator, "provider") and evaluator.provider is not None:
            # 尝试加载
            df = evaluator.provider.load_price_data(
                universe=universe,
                start_date=start_date,
                end_date=end_date,
            )
            result = set(df.columns)
            cache[cache_key] = result
            while len(cache) > _P16_CACHE_CAP:
                cache.popitem(last=False)
            return result
    except Exception:
        pass
    return set()


def filter_seeds_for_fields(
    seeds: Iterable[str],
    available_fields: set[str],
    *,
    silent: bool = True,
) -> List[str]:
    """过滤种子列表：只保留引用字段全部可用的公式

    Args:
        seeds: 待过滤的种子公式列表
        available_fields: 数据池可用字段集合（如 {"close","volume","vwap","returns",...}）
        silent: True=静默丢弃（不打印 warning），False=打印 warning

    Returns:
        过滤后的种子列表
    """
    if not available_fields:
        return list(seeds)  # 无可用字段信息 → 不过滤

    seeds = list(seeds)  # materialize before iteration (v4.1: avoid iterator exhaustion)
    filtered = []
    dropped = []
    for seed in seeds:
        fields = _extract_fields(seed)
        if not fields or fields.issubset(available_fields):
            filtered.append(seed)
        else:
            missing = fields - available_fields
            dropped.append((seed, missing))

    if dropped and not silent:
        for seed, missing in dropped:
            logger.info(f"[SeedFilter] 跳过 '{seed[:50]}...' (缺字段 {missing})")

    if dropped:
        logger.debug(f"[SeedFilter] 过滤: 保留 {len(filtered)}/{len(list(seeds))} 个种子")

    return filtered


def is_seed_compatible(seed: str, available_fields: set[str]) -> bool:
    """单条种子是否兼容数据池字段"""
    fields = _extract_fields(seed)
    return not fields or fields.issubset(available_fields)




def is_pool_actionable(
    ctx, pool: str, *,
    min_stocks: int = GA_MIN_STOCKS,
    min_dates: int = GA_MIN_DATES,
    log_level: int = logging.DEBUG,
) -> bool:
    """Check if a pool has enough data for the calling stage.

    Args:
        ctx: Pipeline context (must have get_market_df(pool) method).
        pool: Pool name to check.
        min_stocks: Minimum number of stocks required (default GA_MIN_STOCKS=30).
                    MCTS callers should pass MCTS_MIN_STOCKS=10.
        min_dates: Minimum number of trading days required (default GA_MIN_DATES=60).
                   MCTS callers should pass MCTS_MIN_DATES=30.
        log_level: Logging level for skip messages (default DEBUG).

    Returns:
        True if pool has sufficient data, False otherwise.
        On unexpected errors, returns True (conservative pass-through).
    """
    try:
        df = ctx.get_market_df(pool)
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            # MagicMock or other non-DataFrame → treat as unverified data.
            # Returning True here means the pool passes the actionability
            # check at the metadata layer; downstream code may still
            # load data and fail loudly if the pool is genuinely empty.
            return True
        n_stocks = df["stock_code"].nunique() if "stock_code" in df.columns else 0
        n_days = df["trade_date"].nunique() if "trade_date" in df.columns else 0
        # P0.3: apply pool-aware threshold relaxation for test/smoke pools.
        effective_min_stocks = pool_size_aware_min_stocks(pool, n_stocks, base=min_stocks)
        effective_min_dates = pool_size_aware_min_dates(pool, n_days, base=min_dates)
        if n_stocks < effective_min_stocks or n_days < effective_min_dates:
            logger.log(
                log_level,
                "[PoolSkip] %s too small (n_stocks=%d < %d or n_days=%d < %d), skipping",
                pool, n_stocks, effective_min_stocks, n_days, effective_min_dates,
            )
            return False
        return True
    except Exception:
        return True  # conservative pass-through on error
