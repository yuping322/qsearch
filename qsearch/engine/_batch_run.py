"""
批量因子挖掘 — 真实数据版 (多种子公式对比)

用法:
  python -m qsearch.engine._batch_run
  python -m qsearch.engine._batch_run --universe hs300 --start 2024-01-01 --end 2024-12-31
"""

import sys
import os

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
try:
    from concurrent.futures import InterpreterShutdownError
except ImportError:
    InterpreterShutdownError = RuntimeError  # Python < 3.14

import numpy as np

from qsearch.engine.zoo import AlphaZoo
from qsearch.engine._expression_tools import ExpressionTools
from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
from qsearch.engine.evaluator import Evaluator
from qsearch.engine.llm.client import MockLLM
try:
    from qsearch.data.provider import DataProvider
except ImportError:  # pragma: no cover - optional legacy provider module
    from typing import Any as DataProvider  # type: ignore[assignment,misc]
from qsearch.engine._time_tracker import report as _time_report
from qsearch.core.defaults import DEFAULT_SEEDS

import logging

logger = logging.getLogger(__name__)


def _safe_submit(ex, fn, *args, **kwargs):
    """Submit a task to a ThreadPoolExecutor without raising if interpreter is shutting down."""
    try:
        return ex.submit(fn, *args, **kwargs)
    except (RuntimeError, InterpreterShutdownError) as e:
        if "interpreter shutdown" in str(e).lower() or "shutdown" in str(e).lower():
            logger.warning(f"  ⚠ Submit skipped (interpreter shutting down): {e}")
            return None
        raise


def assign_grade(score: float) -> str:
    if score >= 0.80: return "A"
    if score >= 0.60: return "B"
    if score >= 0.40: return "C"
    if score >= 0.20: return "D"
    return "E"


SEEDS = list(DEFAULT_SEEDS)


def create_llm(llm_type: str = "mock"):
    """创建 LLM 客户端。"""
    if llm_type == "deepseek":
        from qsearch.engine.llm.client import DeepSeekClient
        return DeepSeekClient()
    elif llm_type == "openai":
        from qsearch.engine.llm.client import OpenAIClient
        return OpenAIClient()
    elif llm_type == "minmax":
        from qsearch.engine.llm.client import DeepSeekClient
        return DeepSeekClient(model="MiniMax-M2.7-highspeed")
    elif llm_type == "kimi":
        from qsearch.engine.llm.client import DeepSeekClient
        DeepSeekClient._load_dotenv()
        return DeepSeekClient(
            api_key=os.environ.get("KIMI_API_KEY"),
            base_url=os.environ.get("KIMI_BASE_URL", "https://api.kimi.com/coding/v1"),
            model=os.environ.get("KIMI_MODEL", "kimi-for-coding"),
            default_headers={"User-Agent": "RooCode/1.0"},
        )
    return MockLLM()


def create_evaluator(universe="small_scale", start_date="2024-01-01",
                     end_date=None, holding_period=5, use_mock=False,
                     l0_ic_threshold=None, l0_ir_threshold=None):
    # BUG-AUDIT (2026-06-06): the previous default end_date="2026-12-31"
    # was a future date that, when this helper was called without an
    # explicit end, would silently inflate the apparent data window to
    # include any rows dated past the run date. Default to today
    # (the same value the rest of the CLI uses) so a caller that
    # doesn't pass end_date never gets a look-ahead-biased default.
    if end_date is None:
        end_date = date.today().isoformat()
    if use_mock:
        return Evaluator(use_mock_fallback=True), "模拟 (5 只虚拟股票)"

    try:
        provider = DataProvider()
        evaluator = Evaluator(
            data_provider=provider,
            universe=universe,
            start_date=start_date,
            end_date=end_date,
            horizon=holding_period,
            l0_ic_threshold=l0_ic_threshold,
            l0_ir_threshold=l0_ir_threshold,
        )
        info = evaluator.get_data_info()
        if info.get("is_mock"):
            label = "模拟 (降级)"
        else:
            label = (f"{info['universe']} ({info['n_stocks']}只), "
                     f"{info['date_min']}~{info['date_max']}, "
                     f"horizon={info['horizon']}d")
        return evaluator, label
    except Exception as e:
        logger.warning(f"数据加载失败: {e}, 降级为模拟")
        return Evaluator(use_mock_fallback=True), "模拟 (降级)"


def run_single_search(seed: str, budget: int, label: str,
                      zoo: AlphaZoo, evaluator: Evaluator, llm,
                      config_overrides: dict = None,
                      stock_pool: str = None, holding_period: int = None) -> FormulaMCTS:
    """
    运行单次 MCTS 搜索，结果直接写入 zoo。

    Args:
        seed: 种子公式
        budget: 搜索预算 (max_children)
        label: 标签 (仅用于日志)
        zoo: F_zoo 实例 (支持持久化)
        evaluator: 评估引擎
        llm: LLM 客户端
        config_overrides: MCTSConfig 覆盖参数
        stock_pool: 股票池 (默认用 evaluator.universe)
        holding_period: 持有期/预测周期 (默认用 evaluator.horizon)

    Returns:
        FormulaMCTS 实例 (含搜索轨迹)
    """
    config_kwargs = dict(max_children=budget, max_total_iterations=budget * 2)
    if config_overrides:
        config_kwargs.update(config_overrides)
    config = MCTSConfig(**config_kwargs)

    mcts = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config)
    mcts.search(
        seed,
        stock_pool=stock_pool or evaluator.universe,
        holding_period=holding_period if holding_period is not None else evaluator.horizon,
    )
    return mcts


def _run_single_seed_worker(seed, label, budget, evaluator, llm_type,
                             stock_pool, holding_period, config_overrides=None):
    """单个种子搜索的工作函数，用于 ThreadPoolExecutor 并行执行。

    每个 worker 有独立的 evaluator clone + 独立内存 zoo。
    """
    _t_seed = time.time()
    logger.info(f"  ▶ [{label}] 开始")
    zoo_i = AlphaZoo(":memory:")
    llm = create_llm(llm_type or "mock")
    evaluator_i = evaluator.clone()

    mcts = run_single_search(
        seed, budget, label, zoo_i, evaluator_i, llm,
        stock_pool=stock_pool, holding_period=holding_period,
        config_overrides=config_overrides,
    )

    entries = sorted(zoo_i, key=lambda e: e.metrics.get('rank_ic', 0) or 0, reverse=True)
    from qsearch.engine._time_tracker import get_tracker as _tt
    _tt().record(f"batch:seed_{label.split('.')[0]}", time.time() - _t_seed)
    logger.info(f"  ✓ [{label}] 完成 {len(entries)} 个因子 ({time.time()-_t_seed:.0f}s)")
    return label, seed, zoo_i, entries, mcts


def run_seeds_parallel(seeds, budget, evaluator, llm_type,
                        stock_pool, holding_period, max_workers=4,
                        config_overrides=None):
    """并行运行多个种子搜索，最后合并结果到持久化 zoo"""
    from qsearch.engine._time_tracker import get_tracker as _tt
    logger.info(f"\n{'='*60}")
    logger.info(f"  并行模式: {len(seeds)} 个种子 × {max_workers} workers")
    logger.info(f"{'='*60}\n")

    t0 = time.time()
    all_results = []

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {}
        for seed, label in seeds:
            valid, _ = ExpressionTools.validate_expression(seed)
            if not valid:
                logger.warning(f"  ✗ [{label}] 无效种子: {seed}")
                continue
            fut = _safe_submit(ex, _run_single_seed_worker,
                            seed, label, budget, evaluator,
                            llm_type, stock_pool, holding_period,
                            config_overrides)
            if fut is not None:
                fut_map[fut] = (seed, label)
            else:
                break  # interpreter shutting down, stop queuing

        for fut in as_completed(fut_map):
            try:
                label, seed, zoo_i, entries, mcts = fut.result()
                all_results.append((label, seed, zoo_i, mcts))
            except Exception as e:
                seed, label = fut_map[fut]
                logger.error(f"  ✗ [{label}] 搜索失败: {e}")

    elapsed = time.time() - t0
    _tt().record("batch:total_parallel", elapsed)
    logger.info(f"\n  并行搜索完成: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    return all_results


def main():
    _t_main = time.time()
    logger.warning("[DEPRECATED] Use `python -m qsearch.pipeline.runner --mode ...` instead")
    parser = argparse.ArgumentParser(description="批量因子挖掘 (真实数据)")
    parser.add_argument("--universe", default="small_scale",
                        help="股票池: small_scale/hs300/csi500/csi1000")
    parser.add_argument("--start", dest="start_date", default="2024-01-01")
    parser.add_argument("--end", dest="end_date", default=date.today().isoformat())
    parser.add_argument("--holding-period", "--horizon", dest="holding_period", type=int, default=5,
                        help="持有期/预测周期 交易日 (默认 5)")
    parser.add_argument("--budget", type=int, default=10,
                        help="每个搜索的迭代预算")
    parser.add_argument("--llm", choices=["mock", "deepseek", "openai"], default="mock",
                        help="LLM 客户端类型")
    parser.add_argument("--db", type=str, default="data/alpha_zoo.db",
                        help="F_zoo 数据库路径 (默认持久化)")
    parser.add_argument("--mock", action="store_true",
                        help="使用模拟数据")
    parser.add_argument("--parallel", action="store_true",
                        help="启用种子级并行搜索")
    parser.add_argument("--workers", type=int, default=4,
                        help="并行 worker 数 (默认 4)")
    args = parser.parse_args()

    # ── 数据接入 ──
    evaluator, data_label = create_evaluator(
        universe=args.universe,
        start_date=args.start_date,
        end_date=args.end_date,
        holding_period=args.holding_period,
        use_mock=args.mock,
    )

    # ── LLM ──
    llm = create_llm(args.llm)
    if args.llm == "deepseek":
        logger.info(f"  LLM: DeepSeek ({llm.model})")
    elif args.llm == "openai":
        logger.info(f"  LLM: OpenAI")
    else:
        logger.info(f"  LLM: Mock (模板驱动)")

    # ── F_zoo ──
    zoo = AlphaZoo(args.db)
    logger.info(f"  F_zoo: {args.db} (已有 {len(zoo)} 个因子)")

    logger.info("=" * 68)
    logger.info(f"  批量因子挖掘报告")
    logger.info(f"  引擎: Alpha Engine · Scheme B (F_zoo)")
    logger.info(f"  数据: {data_label}")
    logger.info(f"  种子公式数: {len(SEEDS)} | 每种子预算 B={args.budget}")
    logger.info("=" * 68)

    if args.parallel:
        # ── 并行种子搜索 ──
        logger.info(f"\n{'─'*68}")
        logger.info(f"  并行模式: {len(SEEDS)} 种子 × {args.workers} workers")
        logger.info(f"{'─'*68}")

        all_results = run_seeds_parallel(
            SEEDS, args.budget, evaluator, args.llm,
            args.universe, args.holding_period, max_workers=args.workers,
        )

        # 合并到持久化 zoo
        merged_count = 0
        for label, seed, zoo_i, mcts in all_results:
            for e in zoo_i:
                if zoo.add(e):
                    merged_count += 1
        logger.info(f"  合并完成: {merged_count} 个新因子 → {args.db}")
    else:
        # ── 串行种子搜索 (原始逻辑) ──
        for seed, label in SEEDS:
            valid, _ = ExpressionTools.validate_expression(seed)
            if not valid:
                logger.warning(f"\n  ✗ [{label}] 无效种子: {seed}")
                continue

            logger.info(f"\n{'─'*68}")
            logger.info(f"  ▶ [{label}] 种子: {seed}")

            zoo_i = AlphaZoo(":memory:")
            mcts = run_single_search(
                seed, args.budget, label, zoo_i, evaluator, llm,
                stock_pool=args.universe, holding_period=args.holding_period,
            )

            stats = zoo_i.stats()
            logger.info(f"  F_zoo: {stats['total']}个 | "
                  f"Avg RIC={stats['rank_ic_avg']:.4f} | "
                  f"Avg Sh={stats['sharpe_avg']:.2f} | "
                  f"Avg To={stats['turnover_avg']:.1%}")

            entries_i = sorted(zoo_i, key=lambda e: e.metrics.get('rank_ic', 0) or 0, reverse=True)
            for i, e in enumerate(entries_i):
                score = zoo_i.aggregate_score(e)
                grade = assign_grade(score)
                # BUG-AUDIT (2026-06-04): coerce every metric field via
                # ``.get(k, 0) or 0`` so a sqlite NULL column (stored as
                # None on legacy entries) does not raise TypeError on the
                # format string. Pre-fix a single NULL column crashed
                # the whole per-factor top-K log block.
                logger.info(f"    [{i+1}] {grade} | F={score:.2f} | RIC={e.metrics.get('rank_ic', 0) or 0:.4f} "
                      f"IC={e.metrics.get('ic_mean', 0) or 0:.4f} IR={e.metrics.get('ic_ir', 0) or 0:.1f} "
                      f"Sh={e.metrics.get('sharpe', 0) or 0:.2f} To={e.metrics.get('turnover', 0) or 0:.0%} | "
                      f"{e.expression[:50]}")
                zoo.add(e)

            all_results.append((label, seed, zoo_i, mcts))

    # ── 跨池对比 ──
    logger.info(f"\n{'='*68}")
    logger.info(f"  全量因子排行榜 (按 RankIC 降序)")
    logger.info(f"{'='*68}")

    all_entries = []
    for label, seed, zoo, mcts in all_results:
        for e in zoo:
            score = zoo.aggregate_score(e)
            all_entries.append((label, e, score))
    all_entries.sort(key=lambda x: x[1].metrics.get('rank_ic', 0) or 0, reverse=True)

    logger.info(f"  {'#':>2} {'来源':<10} {'等级':>4} {'F':>5} {'RankIC':>7} {'IC':>7} {'IR':>5} "
          f"{'Sharpe':>7} {'Turn':>6} {'ORS':>4} {'股票池':<8} {'家族':<14} 公式")
    logger.info(f"  {'--':>2} {'---':<10} {'--':>4} {'-':>5} {'----':>7} {'----':>7} {'---':>5} "
          f"{'----':>7} {'----':>6} {'---':>4} {'------':<8} {'---':<14}  ----")

    for i, (label, e, score) in enumerate(all_entries[:20], 1):
        grade = assign_grade(score)
        # BUG-AUDIT (2026-06-04): same coercion pattern as the per-factor
        # top-K log above — a sqlite NULL column would otherwise crash
        # the cross-pool summary header.
        logger.info(f"  [{i:2}] {label:<10} {grade:>4} {score:>5.2f} "
              f"{e.metrics.get('rank_ic', 0) or 0:>7.4f} {e.metrics.get('ic_mean', 0) or 0:>7.4f} "
              f"{e.metrics.get('ic_ir', 0) or 0:>5.1f} {e.metrics.get('sharpe', 0) or 0:>7.2f} "
              f"{e.metrics.get('turnover', 0) or 0:>5.0%} {e.llm_overfitting_score:>4.0f} "
              f"{e.stock_pool:<8} {e.operator_family:<14} {e.expression[:40]}")

    # ── 等级分布 ──
    grade_counts = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}
    for _, e, score in all_entries:
        grade_counts[assign_grade(score)] += 1
    total = max(len(all_entries), 1)
    logger.info(f"\n  等级分布: " + " | ".join(
        f"{g}: {grade_counts[g]}({grade_counts[g]/total*100:.0f}%)"
        for g in ["A", "B", "C", "D", "E"]
    ))

    # ── 算子家族分布 ──
    family_data = {}
    for _, e, _ in all_entries:
        f = e.operator_family
        if f not in family_data:
            family_data[f] = {"c": 0, "ics": []}
        family_data[f]["c"] += 1
        # BUG-AUDIT (2026-06-04): coerce so the subsequent min(d['ics'])/
        # max(d['ics']) does not raise when a legacy entry has rank_ic=None.
        family_data[f]["ics"].append(e.metrics.get('rank_ic', 0) or 0)

    logger.info(f"\n  算子家族:")
    for fam, d in sorted(family_data.items(), key=lambda x: -x[1]["c"]):
        logger.info(f"    {fam:<20} {d['c']:>2}个  RIC=[{min(d['ics']):.4f}~{max(d['ics']):.4f}]")

    # ── 综合统计 ──
    total_factors = len(zoo)
    # BUG-AUDIT (2026-06-04): aggregate list comprehensions also coerce
    # so np.mean/np.median downstream receive only numbers.
    all_ics = [e.metrics.get('rank_ic', 0) or 0 for _, e, _ in all_entries]
    all_shs = [e.metrics.get('sharpe', 0) or 0 for _, e, _ in all_entries]

    logger.info(f"\n  综合统计:")
    logger.info(f"    发现因子: {total_factors} 个")
    if all_ics:
        logger.info(f"    RankIC: 均值={np.mean(all_ics):.4f} 中位数={np.median(all_ics):.4f} "
              f"[{min(all_ics):.4f}~{max(all_ics):.4f}]")
        logger.info(f"    Sharpe: 均值={np.mean(all_shs):.2f} 中位数={np.median(all_shs):.2f}")

    # ── 分池统计 ──
    pool_counts = {}
    for _, e, _ in all_entries:
        p = e.stock_pool or "unknown"
        pool_counts.setdefault(p, {"total": 0, "a": 0})
        pool_counts[p]["total"] += 1
        if assign_grade(zoo.aggregate_score(e)) == "A":
            pool_counts[p]["a"] += 1
    if len(pool_counts) > 1:
        logger.info(f"\n  分池统计:")
        for p, c in sorted(pool_counts.items()):
            logger.info(f"    {p:<12} {c['total']:>2}个因子, A级 {c['a']:>2}个")

    logger.info(f"\n  F_zoo 已持久化到: {args.db} ({len(zoo)} 个因子)")
    logger.info(f"  完成. (总耗时: {time.time()-_t_main:.0f}s)")

    # ── 打印全系统耗时明细 ──
    _time_report()


if __name__ == "__main__":
    main()
