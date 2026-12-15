#!/usr/bin/env python3
"""
qsearch.engine — Scheme B: F_zoo 驱动的因子挖掘引擎入口 (真实数据版)

命令行使用:

  # 真实数据: 沪深300, 2024年全年, 10步MCTS
  python -m qsearch.engine --universe hs300 --start 2024-01-01 --end 2024-12-31 --iterations 10

  # 小规模快速测试 (5只股票)
  python -m qsearch.engine --universe small_scale --start 2023-01-01 --end 2025-12-31

  # 模拟数据降级 (无数据时使用)
  python -m qsearch.engine --mock --iterations 8

  # 查看已有 F_zoo 统计
  python -m qsearch.engine --db alpha_zoo.db --zoo-stats
"""

import argparse
import sys
import os
from pathlib import Path


from qsearch.engine.zoo import AlphaZoo
from qsearch.engine._expression_tools import ExpressionTools
from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
from qsearch.engine.evaluator import Evaluator
from qsearch.engine.llm.client import MockLLM
from qsearch.engine.diff.searcher import DiffAlphaSearcher, DiffSearchConfig
try:
    from qsearch.data.provider import DataProvider
except ImportError:  # pragma: no cover - optional legacy provider module
    from typing import Any as DataProvider  # type: ignore[assignment,misc]
import logging
from datetime import date

from qsearch.core.logging import setup_logging

logger = logging.getLogger(__name__)


def main():
    setup_logging()
    parser = argparse.ArgumentParser(
        description="Alpha Engine — F_zoo 驱动的因子挖掘引擎 (真实数据版)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 小规模测试
  python -m qsearch.engine --universe small_scale --start 2023-01-01 --end 2025-12-31

  # 沪深300挖掘
  python -m qsearch.engine --universe hs300 --start 2024-01-01 --end 2024-12-31 --iterations 15

  # 多股票池批量
  python -m qsearch.engine --seed "rank(ts_corr(close, volume, 20))" --universe csi500 --iterations 12
        """,
    )
    # ── 数据参数 ──
    parser.add_argument("--universe", type=str, default="small_scale",
                        help="股票池: small_scale(5只)/hs300/csi500/csi1000/all_a")
    parser.add_argument("--start", dest="start_date", type=str, default="2024-01-01",
                        help="数据起始日期 (YYYY-MM-DD)")
    parser.add_argument("--end", dest="end_date", type=str,
                        default=date.today().isoformat(),
                        help="数据结束日期 (YYYY-MM-DD)，默认今天")
    parser.add_argument("--mock", action="store_true",
                        help="使用模拟数据 (无需真实数据)")
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="数据缓存目录 (默认: data/)")

    # ── MCTS 参数 ──
    parser.add_argument("--seed", type=str, default="rank(close / open - 1)",
                        help="种子公式")
    parser.add_argument("--iterations", type=int, default=10,
                        help="初始搜索预算 B (默认 10)")
    parser.add_argument("--holding-period", "--horizon", dest="holding_period", type=int, default=5,
                        help="持有期/预测周期 交易日 (默认 5)")
    parser.add_argument("--c-param", type=float, default=1.0,
                        help="UCT 探索系数")

    # ── DiffSearch 可微优化参数 ──
    parser.add_argument("--enable-diff-optimize", action="store_true",
                        help="MCTS 内嵌 DiffSearch 梯度精调 (替代参数网格)")
    parser.add_argument("--standalone-diff", action="store_true",
                        help="独立 DiffSearch 模式 (不运行 MCTS)")
    parser.add_argument("--diff-search-iters", type=int, default=2000,
                        help="DiffSearch 高温搜索迭代数 (默认 2000)")
    parser.add_argument("--diff-harden-iters", type=int, default=1500,
                        help="DiffSearch 退火硬化迭代数 (默认 1500)")
    parser.add_argument("--seed-formulas", type=str, nargs="*", default=None,
                        help="DiffSearch 多种子公式 (空格分隔, --standalone-diff 时使用)")

    # ── 其他 ──
    parser.add_argument("--db", type=str, default="alpha_zoo.db",
                        help="F_zoo 数据库路径 (默认 alpha_zoo.db 持久化)")
    parser.add_argument("--llm", choices=["mock", "openai", "deepseek"], default="mock",
                        help="LLM 类型")
    parser.add_argument("--zoo-stats", action="store_true",
                        help="仅显示 F_zoo 统计")

    # ── OOS 样本外验证 ──
    parser.add_argument("--oos-test", action="store_true",
                        help="对top因子做walk-forward样本外验证")
    parser.add_argument("--oos-top-n", type=int, default=10,
                        help="OOS验证的因子数量 (默认10)")
    parser.add_argument("--oos-train-years", type=int, default=3,
                        help="OOS训练窗口年数 (默认3)")
    parser.add_argument("--oos-test-years", type=int, default=1,
                        help="OOS测试窗口年数 (默认1)")

    # ── 跨池验证 ──
    parser.add_argument("--cross-pool", action="store_true",
                        help="对top因子做4池跨池验证")
    parser.add_argument("--cross-pool-top-n", type=int, default=20,
                        help="跨池验证的因子数量 (默认20)")

    # ── WQ模拟预筛 ──
    parser.add_argument("--wq-sim", action="store_true",
                        help="对因子做WQ提交模拟预筛")

    parser.add_argument("--verbose", "-v", action="store_true",
                        help="详细输出")
    args = parser.parse_args()

    logger.info("=" * 68)
    logger.info("  Alpha Engine — Scheme B (F_zoo)")
    logger.info("  真实 A 股数据接入版")
    logger.info("=" * 68)

    # ── 1. F_zoo ──
    zoo = AlphaZoo(args.db)
    logger.info(f"[1/5] F_zoo: {args.db}")
    if args.zoo_stats:
        _show_zoo_stats(zoo)
        return

    # ── 2. 数据接入 ──
    if args.mock:
        from qsearch.data.sim import DataSimulator
        evaluator = Evaluator(use_mock_fallback=True)
        logger.info(f"[2/5] 数据: 模拟 (5 只虚拟股票)  [--mock]")
    else:
        try:
            provider = DataProvider(cache_dir=args.cache_dir)
            evaluator = Evaluator(
                data_provider=provider,
                universe=args.universe,
                start_date=args.start_date,
                end_date=args.end_date,
                horizon=args.holding_period,
            )
            info = evaluator.get_data_info()
            if info.get("is_mock"):
                logger.info(f"[2/5] 数据: 降级为模拟")
            else:
                logger.info(f"[2/5] 数据: {info.get('universe', '?')} "
                      f"({info.get('n_stocks', 0)} 只股票, "
                      f"{info.get('n_records', 0):,} 条记录, "
                      f"{info.get('date_min', '?')} ~ {info.get('date_max', '?')})")
        except Exception as e:
            logger.error(f"[2/5] 数据加载失败: {e}")
            logger.info(f"      降级为模拟数据 ...")
            evaluator = Evaluator(use_mock_fallback=True)

    # ── 2b. 独立 DiffSearch 模式 (无需 LLM/MCTS) ──
    if args.standalone_diff:
        logger.info("="*68)
        logger.info(f"  DiffSearch 独立搜索模式")
        logger.info("="*68)
        searcher = DiffAlphaSearcher()
        seed_formulas = args.seed_formulas or []
        if seed_formulas:
            logger.info(f"  种子公式: {seed_formulas}")
            results = searcher.multi_seed_search(
                seed_formulas=seed_formulas,
                universe=args.universe,
                start_date=args.start_date,
                end_date=args.end_date,
                horizon=args.holding_period,
            )
        else:
            logger.info(f"  随机初始化搜索 (3 seeds)")
            results = []
            for i in range(3):
                r = searcher.search_from_scratch(
                    universe=args.universe,
                    start_date=args.start_date,
                    end_date=args.end_date,
                    horizon=args.holding_period,
                    search_iters=args.diff_search_iters,
                    hardening_iters=args.diff_harden_iters,
                    verbose=args.verbose,
                )
                results.append(r)
        logger.info(f"  DiffSearch 结果:")
        logger.info(f"  {'─'*60}")
        for i, r in enumerate(results):
            label = "✓" if r.verified else "✗"
            logger.info(f"  [{i+1}] {label} IC={r.ic:+.4f}  {r.expression}")
        logger.info(f"  Best IC: {max(results, key=lambda x: x.ic).ic:+.4f}")
        return

    # ── 2c. OOS 样本外验证 (无需LLM/MCTS) ──
    if args.oos_test:
        logger.info("="*68)
        logger.info(f"  OOS Walk-Forward 样本外验证")
        logger.info("="*68)
        if args.mock or getattr(evaluator, '_is_mock', False):
            logger.warning("OOS验证需要真实数据, --mock 时不可用")
            return
        from qsearch.engine._oos_validator import OOSValidator
        provider = evaluator.provider
        oos = OOSValidator(
            data_provider=provider,
            expression_parser=evaluator.expression_parser,
            train_years=args.oos_train_years,
            test_years=args.oos_test_years,
        )
        top_entries = sorted(
            zoo, key=lambda e: e.metrics.get('rank_ic', 0), reverse=True
        )[:args.oos_top_n]

        all_passed = 0
        for i, entry in enumerate(top_entries):
            result = oos.validate(
                entry.expression,
                stock_pool=entry.stock_pool or "csi1000",
                horizon=entry.horizon or 10,
            )
            passed = result.composite_score >= 60 and abs(result.oos_rank_ic) >= 0.03
            if passed:
                all_passed += 1
            label = "✓" if passed else "✗"
            logger.info(f"  [{i+1}/{args.oos_top_n}] {label} {entry.expression[:70]}")
            logger.info(result.summary())
        logger.info(f"  OOS通过率: {all_passed}/{args.oos_top_n}")
        logger.info()
        return

    # ── 2d. 跨池验证 (无需LLM/MCTS) ──
    if args.cross_pool:
        logger.info("="*68)
        logger.info(f"  跨池稳定性验证 (hs300/csi500/csi1000/all_a)")
        logger.info("="*68)
        if args.mock or getattr(evaluator, '_is_mock', False):
            logger.warning("跨池验证需要真实数据, --mock 时不可用")
            return
        from qsearch.engine._cross_pool_validator import CrossPoolValidator
        cv = CrossPoolValidator(
            data_provider=evaluator.provider,
            expression_parser=evaluator.expression_parser,
        )
        top_entries = sorted(
            zoo, key=lambda e: e.metrics.get('rank_ic', 0), reverse=True
        )[:args.cross_pool_top_n]
        all_passed = 0
        for i, entry in enumerate(top_entries):
            result = cv.validate(
                entry.expression,
                horizon=entry.horizon or 10,
            )
            passed = result.cross_pool_score >= 60 and result.ic_direction_consistency >= 0.75
            if passed:
                all_passed += 1
            label = "✓" if passed else "✗"
            logger.info(f"  [{i+1}/{args.cross_pool_top_n}] {label} {entry.expression[:60]}")
            logger.info(result.summary())
        logger.info(f"  跨池通过率: {all_passed}/{args.cross_pool_top_n}")
        logger.info()
        return

    # ── 2e. WQ提交模拟预筛 ──
    if args.wq_sim:
        logger.info("="*68)
        logger.info(f"  WQ 提交模拟预筛")
        logger.info("="*68)
        from qsearch.engine._wq_optimizer import simulate_wq_tests
        top_entries = sorted(
            zoo, key=lambda e: e.metrics.get('rank_ic', 0), reverse=True
        )[:args.cross_pool_top_n]
        n_submittable = 0
        for i, entry in enumerate(top_entries[:30]):
            result = simulate_wq_tests(
                entry.metrics,
                expression=entry.expression,
                n_stocks=300,
            )
            if result.estimated_submittable:
                n_submittable += 1
            label = "✓" if result.estimated_submittable else " "
            logger.info(f"  [{i+1}] {label} {entry.expression[:70]}")
            logger.info(result.summary())
        logger.info(f"  WQ预估可提交: {n_submittable}/{min(30, len(top_entries))}")
        logger.info()
        return

    # ── 3. LLM ──
    if args.llm == "openai":
        from qsearch.engine.llm.client import OpenAIClient
        llm = OpenAIClient()
        logger.info(f"[3/5] LLM: OpenAI")
    elif args.llm == "deepseek":
        from qsearch.engine.llm.client import DeepSeekClient
        llm = DeepSeekClient()
        logger.info(f"[3/5] LLM: DeepSeek ({llm.model})")
    else:
        llm = MockLLM()
        logger.info(f"[3/5] LLM: Mock (模板驱动)")

    # ── 4. MCTS 配置 ──
    config = MCTSConfig(
        max_children=args.iterations,
        c_param=args.c_param,
        max_total_iterations=args.iterations * 2,
        enable_diff_optimize=args.enable_diff_optimize,
        diff_search_iters=args.diff_search_iters,
        diff_harden_iters=args.diff_harden_iters,
    )
    diff_tag = " + DiffSearch" if args.enable_diff_optimize else ""
    logger.info(f"[4/5] MCTS{diff_tag}: B={config.max_children}, c={config.c_param}, "
          f"holding_period={args.holding_period}d")

    # ── 5. 验证种子公式 ──
    valid, msg = ExpressionTools.validate_expression(args.seed)
    if not valid:
        logger.error(f"[5/5] ❌ 种子公式无效: {msg}")
        sys.exit(1)
    logger.info(f"[5/5] 种子公式: {args.seed}")

    # ── 6. 执行搜索 ──
    try:
        mcts = FormulaMCTS(
            zoo=zoo,
            evaluator=evaluator,
            llm=llm,
            config=config,
        )

        results = mcts.search(
            seed_formula=args.seed,
            stock_pool=args.universe,
            holding_period=args.holding_period,
        )

        _show_results(zoo, evaluator, results, args.verbose)

    except KeyboardInterrupt:
        logger.warning("搜索被用户中断.")
        _show_results(zoo, evaluator, list(zoo), args.verbose)
    except Exception as e:
        logger.error(f"搜索失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    if args.db != ":memory:":
        logger.info(f"F_zoo 已持久化到: {args.db}")


def _grade(score: float) -> str:
    if score >= 0.80: return 'A'
    if score >= 0.60: return 'B'
    if score >= 0.40: return 'C'
    if score >= 0.20: return 'D'
    return 'E'


def _explain_ric(ric: float) -> str:
    if ric is None or abs(ric) < 0.005: return '无效'
    if abs(ric) < 0.01: return '弱'
    if abs(ric) < 0.02: return '偏弱'
    if abs(ric) < 0.04: return '可用'
    if abs(ric) < 0.06: return '良好'
    return '优秀'


def _explain_sharpe(sh: float) -> str:
    if sh is None or sh < 0: return '为负'
    if sh < 0.5: return '偏低'
    if sh < 1.0: return '一般'
    if sh < 1.5: return '不错'
    if sh < 2.0: return '良好'
    return '优秀'


def _explain_turnover(to: float) -> str:
    if to is None: return '未知'
    if to > 0.5: return '过高'
    if to > 0.3: return '偏高'
    if to > 0.15: return '中等'
    if to > 0.05: return '低'
    return '极低'


def _interpret_formula(entry) -> str:
    """根据算子和字段给出通俗解释"""
    ops = entry.operators
    fields = entry.fields
    family = entry.operator_family

    interps = {
        'cross_sectional': '横截面排名/标准化类，比较股票间的相对强弱',
        'momentum':        '动量/变化类，捕捉价格的短期方向/加速度',
        'correlation':     '量价相关性类，衡量价格与成交量的协同关系',
        'volatility':      '波动率类，捕捉价格区间的扩张/收缩',
        'smoothing':       '时序滑动窗口平滑类，捕捉趋势或均值回归',
        'window_agg':      '滚动窗口聚合类，统计时序区间特征',
        'technical':       '技术指标类，传统量价技术分析',
        'conditional':     '条件过滤类，条件选股或截断',
        'transform':       '数学变换类，函数映射与比较',
        'arithmetic':      '基础运算类',
        'ts_decay_linear': '时序滑动窗口类，捕捉价格/成交量的趋势或均值回归',
        'ts_corr':         '量价相关性类，衡量价格与成交量的协同关系',
        'ts_delta':        '动量/变化类，捕捉价格的短期方向/加速度',
        'ts_volatility':   '波动率类，捕捉价格区间的扩张/收缩',
        'ts_std':          '波动率类，衡量价格或成交量的波动幅度',
    }
    desc = interps.get(family, family)

    # 更具体的解读
    if 'ts_corr' in ops:
        return f'量价相关系数信号, {desc}'
    if 'vwap' in fields:
        return f'VWAP偏离信号, 捕捉价格回归均值的机会, {desc}'
    if 'ts_delta' in ops and 'close' in fields:
        return f'价格动量/反转信号, 捕捉短期趋势, {desc}'
    if 'volume' in fields and 'ts_mean' in ops:
        return f'成交量异常信号, 捕捉放量/缩量背后的情绪变化, {desc}'
    if 'close' in fields and 'open' in fields:
        return f'开盘价相对强度, 捕捉盘前情绪延续性, {desc}'
    if 'high' in fields and 'low' in fields:
        return f'日内波动信号, 捕捉价格发现过程中的波动信息, {desc}'
    return f'{desc}'


def _show_results(zoo: AlphaZoo, evaluator: Evaluator, results: list, verbose: bool):
    logger.info("="*68)
    logger.info(f"  挖掘报告")
    logger.info("="*68)

    info = evaluator.get_data_info()
    if not info.get("is_mock", True):
        logger.info(f"  数据: {info['universe']} ({info['n_stocks']}只), "
              f"{info['date_min']}~{info['date_max']}, horizon={info['horizon']}d")
    else:
        logger.info(f"  数据: 模拟 (降级模式)")

    stats = zoo.stats()
    logger.info(f"  F_zoo: {stats['total']} 个因子 | "
          f"平均 RankIC={stats.get('rank_ic_avg', 0.0):.4f} | "
          f"平均 Sharpe={stats.get('sharpe_avg', 0.0):.2f}")

    if stats['families']:
        logger.info(f"  算子家族: {', '.join(f'{k}={v}' for k, v in sorted(stats['families'].items(), key=lambda x: -x[1]))}")

    if results:
        logger.info(f"{'━'*68}")
        for i, entry in enumerate(results[:20]):
            score = zoo.aggregate_score(entry)
            grade = _grade(score)
            ric = entry.metrics['rank_ic']
            sh = entry.metrics['sharpe']
            to = entry.metrics['turnover']
            ic = entry.metrics['ic_mean']
            ir = entry.metrics['ic_ir']
            ors = entry.llm_overfitting_score
            interp = entry.llm_interpretability_score

            logger.info(f"  [{i+1:2}] 等级 {grade}  F={score:.2f}")
            logger.info(f"       公式: {entry.expression}")
            logger.info(f"       RankIC={ric:.4f} ({_explain_ric(ric)})  |  "
                  f"IC={ic:.4f}  |  IR={ir:.1f}")
            logger.info(f"       Sharpe={sh:.2f} ({_explain_sharpe(sh)})  |  "
                  f"Turnover={to:.0%} ({_explain_turnover(to)})  |  "
                  f"ORS={ors:.0f}  |  可解释性={interp:.0f}")
            logger.info(f"       家族: {entry.operator_family}  |  "
                  f"算子: {', '.join(entry.operators)}  |  嵌套深度={entry.nesting_depth}")
            logger.info(f"       股票池: {entry.stock_pool or '无'}  |  预测周期: {entry.horizon}d")
            logger.info(f"       └─ {_interpret_formula(entry)}")
            if verbose and entry.percentile_ranks:
                pr = entry.percentile_ranks
                logger.info(f"          百分位: E(有效性)={pr['effectiveness']:.0%}  "
                      f"S(稳定性)={pr['stability']:.0%}  "
                      f"T(换手)={pr['turnover']:.0%}")
    else:
        logger.info("  (无因子通过有效性阈值)")

    logger.info(f"  共 {stats['total']} 个因子 | FSA 子树指纹: {len(zoo._subtree_index)}")
    db_path = getattr(zoo, 'db_path', 'alpha_zoo.db')
    if db_path and db_path != ":memory:":
        logger.info(f"  DB: {db_path}")
    logger.info()


def _show_zoo_stats(zoo: AlphaZoo):
    stats = zoo.stats()
    logger.info("="*68)
    logger.info(f"  F_zoo 因子库报告")
    logger.info("="*68)

    # ── 1. 概览 ──
    logger.info(f"  概览")
    logger.info(f"  ────")
    if stats['total'] == 0:
        logger.info(f"  F_zoo 为空。请先运行搜索:")
        logger.info(f"    python3 -m qsearch.engine --iterations 10")
        return
    logger.info(f"  共 {stats['total']} 个有效因子, 覆盖 {len(stats['families'])} 个算子家族")
    logger.info(f"  平均 RankIC: {stats['rank_ic_avg']:.4f}  "
          f"(>0.02=可用, >0.05=优秀)")
    logger.info(f"  平均 Sharpe: {stats['sharpe_avg']:.2f}  "
          f"(>1.0=不错, >2.0=优秀)")
    logger.info(f"  平均 Turnover: {stats['turnover_avg']:.1%}  "
          f"(<15%=低, <30%=可接受)")

    # ── 0.5 分池概览 ──
    pool_counts = {}
    for e in zoo:
        p = e.stock_pool or "unknown"
        pool_counts[p] = pool_counts.get(p, 0) + 1
    if len(pool_counts) > 1 or (pool_counts and list(pool_counts.keys()) != ["unknown"]):
        logger.info(f"  股票池分布:")
        for p, c in sorted(pool_counts.items()):
            logger.info(f"    {p:<12} {c:>2}个因子")

    # ── 0.6 质量警告 ──
    mock_count = sum(1 for e in zoo if e.metrics.get("metric_path") == "mock")
    full_count = stats['total'] - mock_count
    if mock_count > 0:
        ratio = mock_count / stats['total']
        logger.info(f"  ⚠ 质量警告: {mock_count}/{stats['total']} ({ratio:.0%}) 的因子使用 Mock 指标")
        logger.info(f"     (仅 {full_count} 个因子经过真实评估)")
        if ratio > 0.5:
            logger.info(f"     ⚠ 警告: Mock 因子占比 > 50%, 统计数据不可靠!")
            logger.info(f"     建议: python -m qsearch.engine._main --zoo-stats --re-evaluate")

    # BUG-02/13: l0_only 警告. l0_only 因子 n_stocks=0, n_dates=0, 但有 rank_ic,
    # 混入 full 统计会拉低平均. 报告时单独算"真实平均".
    l0_count = sum(1 for e in zoo if e.metrics.get("metric_path") == "l0_only")
    if l0_count > 0:
        l0_ratio = l0_count / stats['total']
        logger.info(f"  ⚠ l0_only 警告: {l0_count}/{stats['total']} ({l0_ratio:.0%}) "
                    f"是 partial evaluation (n_stocks=0, n_dates=0)")
        real_entries = [e for e in zoo if e.metrics.get("metric_path") != "l0_only"]
        if real_entries:
            try:
                import numpy as _np
                real_ric = float(_np.mean([e.metrics.get("rank_ic", 0) or 0 for e in real_entries]))
                real_sharpe = float(_np.mean([e.metrics.get("sharpe", 0) or 0 for e in real_entries]))
                real_turnover = float(_np.mean([e.metrics.get("turnover", 0) or 0 for e in real_entries]))
            except ImportError:
                # Fallback if numpy unavailable (paranoid)
                real_ric = sum(e.metrics.get("rank_ic", 0) or 0 for e in real_entries) / len(real_entries)
                real_sharpe = sum(e.metrics.get("sharpe", 0) or 0 for e in real_entries) / len(real_entries)
                real_turnover = sum(e.metrics.get("turnover", 0) or 0 for e in real_entries) / len(real_entries)
            logger.info(f"     真实平均 (排除 l0_only, n={len(real_entries)}):")
            logger.info(f"       RankIC={real_ric:.4f}, Sharpe={real_sharpe:.2f}, "
                        f"Turnover={real_turnover:.2%}")
        if l0_ratio > 0.05:
            logger.info(f"     ⚠ l0_only 占比 > 5%, 平均指标被严重污染")

    # 跨池重复统计
    norm_exprs = {}
    for e in zoo:
        k = e.normalized_expr
        if k not in norm_exprs:
            norm_exprs[k] = set()
        norm_exprs[k].add(e.stock_pool or "default")
    cross_pool_dups = sum(1 for pools in norm_exprs.values() if len(pools) > 1)
    if cross_pool_dups > 0:
        logger.info(f"  跨池重复: {cross_pool_dups} 个公式存在于多个股票池中")

    # ── 2. 因子列表 ──
    entries = sorted(zoo, key=lambda e: e.metrics.get('rank_ic', 0), reverse=True)
    logger.info(f"  因子详情 (按 RankIC 降序)")
    logger.info(f"  ─{'─'*60}")
    for i, entry in enumerate(entries[:3]):
        score = zoo.aggregate_score(entry)
        grade = _grade(score)
        ric = entry.metrics['rank_ic']
        sh = entry.metrics['sharpe']
        to = entry.metrics['turnover']

        logger.info(f"  [{i+1}] 等级 {grade}  F={score:.2f}")
        logger.info(f"  公式: {entry.expression}")
        ric_tag = _explain_ric(ric)
        sh_tag = _explain_sharpe(sh)
        to_tag = _explain_turnover(to)
        logger.info(f"  ├─ RankIC={ric:.4f} ({ric_tag})")
        logger.info(f"  ├─ Sharpe={sh:.2f} ({sh_tag})")
        logger.info(f"  ├─ Turnover={to:.0%} ({to_tag})")
        logger.info(f"  ├─ 算子: {', '.join(entry.operators)}")
        logger.info(f"  └─ {_interpret_formula(entry)}")

    # ── 3. 等级分布（各等级平均指标）──
    grade_buckets = {"A": [], "B": [], "C": [], "D": [], "E": []}
    for e in entries:
        grade_buckets[_grade(zoo.aggregate_score(e))].append(e)

    logger.info(f"  等级分布")
    logger.info(f"  ─{'─'*60}")
    logger.info(f"  (RankIC>0.02=可用 >0.05=优秀 | IC_IR>0.5=不错 >1.0=优秀 | Sharpe>1.0=不错 >2.0=优秀 | Turnover<15%=低 <30%=可接受)")
    logger.info(f"  (Eff/Stab: 百分位越高越好 | ORS: <30=低过拟合风险 | Depth: 3-6=合理)")
    for g in ["A", "B", "C", "D", "E"]:
        bucket = grade_buckets[g]
        n = len(bucket)
        if n == 0:
            continue
        avg_ric = sum(e.metrics.get('rank_ic', 0) for e in bucket) / n
        avg_icir = sum(e.metrics.get('ic_ir', 0) for e in bucket) / n
        avg_sharpe = sum(e.metrics.get('sharpe', 0) for e in bucket) / n
        avg_to = sum(e.metrics.get('turnover', 0) for e in bucket) / n
        avg_eff = sum(e.percentile_ranks.get('effectiveness', 0) for e in bucket) / n
        avg_stab = sum(e.percentile_ranks.get('stability', 0) for e in bucket) / n
        avg_ors = sum(e.llm_overfitting_score for e in bucket) / n
        avg_depth = sum(e.nesting_depth for e in bucket) / n
        logger.info(f"  {g}: {n:>4}个  RankIC={avg_ric:+.4f}  IC_IR={avg_icir:+.2f}  Sharpe={avg_sharpe:+.2f}  Turnover={avg_to:.1%}  Eff={avg_eff:.0%}  Stab={avg_stab:.0%}  ORS={avg_ors:.1f}  Depth={avg_depth:.1f}")

    # ── 4. 算子家族 ──
    families = stats['families']
    logger.info(f"  算子家族")
    logger.info(f"  ─{'─'*60}")
    family_desc = {
        'cross_sectional': '横截面排名/标准化',
        'momentum':        '价格动量/变化',
        'correlation':     '量价相关性',
        'volatility':      '波动率/高阶矩',
        'smoothing':       '时序滑动窗口平滑',
        'window_agg':      '滚动窗口聚合',
        'technical':       '技术指标',
        'conditional':     '条件过滤',
        'transform':       '数学变换',
        'arithmetic':      '基础运算',
        'ts_decay_linear': '时序滑动窗口平滑',
        'ts_corr':         '量价相关性',
        'ts_delta':        '价格动量/变化',
        'ts_volatility':   '波动率/高阶矩',
        'ts_std':          '波动率/高阶矩',
        'ts_rank':         '滚动窗口聚合',
        'ts_av_diff':      '时序滑动窗口平滑',
        'ts_shift':        '滚动窗口聚合',
        'ts_sign':         '横截面排名/标准化',
        'boll_mid':        '技术指标',
        'sign':            '数学变换',
        'power':           '数学变换',
        'unknown':         '⚠ 未分类 (BUG-07: 需检查 OPERATOR_CATEGORY)',  # BUG-07
    }
    for fam, count in sorted(families.items(), key=lambda x: -x[1]):
        # BUG-AUDIT (2026-06-04): use `.get('rank_ic', 0) or 0` so an
        # entry missing the key, or with a stored None (sqlite NULL),
        # does not raise KeyError / TypeError. Same coercion pattern as
        # runner.py:365 and zoo.py:_raw_entry_dict.
        ics = [(e.metrics.get('rank_ic', 0) or 0)
               for e in zoo if e.operator_family == fam]
        desc = family_desc.get(fam, fam)
        if ics:
            logger.info(f"  {fam:<20}  {count:>2}个  RankIC=[{min(ics):.4f}~{max(ics):.4f}]  ({desc})")

    # ── 5. WQ 评分总览 ──
    # WQ scoring is now a pipeline chokepoint (qsearch.wq._chokepoint)
    # — every factor entering the zoo has the 8 core wq_* columns
    # populated. Always show this section.
    wq_entries = [e for e in zoo if e.metrics.get("wq_fitness", 0) is not None]
    if wq_entries:
        logger.info(f"  WQ 评分总览")
        logger.info(f"  ─{'─'*60}")
        n_total = len(wq_entries)
        n_with_fitness = sum(1 for e in wq_entries
                            if (e.metrics.get("wq_fitness", 0) or 0) > 0)
        n_submittable = sum(1 for e in wq_entries
                           if e.metrics.get("wq_submittable", 0))
        avg_fitness = sum(e.metrics.get("wq_fitness", 0) or 0
                         for e in wq_entries) / max(n_total, 1)
        avg_sharpe = sum(e.metrics.get("wq_sharpe", 0) or 0
                        for e in wq_entries) / max(n_total, 1)
        logger.info(f"  总数: {n_total}  含评分: {n_with_fitness}  "
                    f"可提交: {n_submittable} ({100*n_submittable/max(n_total,1):.0f}%)")
        logger.info(f"  平均 WQ fitness: {avg_fitness:.3f}  "
                    f"平均 WQ sharpe: {avg_sharpe:.2f}")

        # Rating 分布
        from collections import Counter
        rating_counts = Counter(
            (e.metrics.get("wq_rating") or "Needs Improvement")
            for e in wq_entries
        )
        rating_order = ["Spectacular", "Excellent", "Good",
                        "Average", "Needs Improvement"]
        rating_strs = [f"{r}={rating_counts.get(r, 0)}"
                        for r in rating_order if rating_counts.get(r, 0) > 0]
        if rating_strs:
            logger.info(f"  Rating 分布: {', '.join(rating_strs)}")

        # Hidden Gems — high WQ fitness + low L0 IC. These are
        # candidates the L0 gate dismisses but WQ BRAIN scoring
        # thinks are interesting; they often pay off under a
        # different (less restrictive) pool, or after a v3
        # multi-mode sweep.
        from qsearch.core.thresholds import L0_IC_MIN
        hidden = [e for e in wq_entries
                  if (e.metrics.get("wq_fitness", 0) or 0) >= 1.0
                  and abs(e.metrics.get("rank_ic", 0) or 0) < L0_IC_MIN]
        if hidden:
            hidden_sorted = sorted(hidden,
                                   key=lambda e: e.metrics.get("wq_fitness", 0),
                                   reverse=True)
            logger.info(f"  Hidden Gems ({len(hidden)} 个高 WQ fitness + 低 L0 IC):")
            for e in hidden_sorted[:5]:
                wf = e.metrics.get("wq_fitness", 0) or 0
                ws = e.metrics.get("wq_sharpe", 0) or 0
                ric = e.metrics.get("rank_ic", 0) or 0
                wr = e.metrics.get("wq_rating", "")
                logger.info(f"    {e.id[:12]}  fitness={wf:.2f}  "
                            f"sharpe={ws:.2f}  rank_ic={ric:+.4f}  rating={wr}")
                logger.info(f"      公式: {e.expression[:80]}")

        # WQ 跨池 / v3 验证 (optional sub-section — only when v2/v3
        # multi-mode has been run via wq/validate.py and the
        # wq_best_* columns are populated).
        v3_entries = [e for e in wq_entries
                      if (e.metrics.get("wq_best_fitness", 0) or 0) > 0]
        if v3_entries:
            logger.info(f"  WQ v2/v3 跨池验证 (validate.py 跑过):")
            logger.info(f"  ─{'─'*40}")
            n_pass_v3 = sum(1 for e in v3_entries
                           if e.metrics.get("wq_submittable", 0))
            logger.info(f"  通过率: {n_pass_v3}/{len(v3_entries)} "
                        f"({100*n_pass_v3/max(len(v3_entries),1):.0f}%)")

            per_pool = {}
            for e in v3_entries:
                p = e.metrics.get("wq_best_pool", "?")
                per_pool.setdefault(p, {"pass": 0, "total": 0})
                per_pool[p]["total"] += 1
                if e.metrics.get("wq_submittable"):
                    per_pool[p]["pass"] += 1
            if per_pool and len(per_pool) > 1:
                logger.info(f"  按最优池分布:")
                for p, s in sorted(per_pool.items(), key=lambda kv: -kv[1]["total"]):
                    logger.info(f"    {p:<25}{s['pass']:>3d}/{s['total']:<3d}  "
                                f"({100*s['pass']/max(s['total'],1):>4.0f}%)")

    # ── 6. 操作提示 ──
    logger.info(f"  操作提示")
    logger.info(f"  ─{'─'*60}")
    db_path = getattr(zoo, 'db_path', 'alpha_zoo.db')
    logger.info(f"  python -m qsearch.pipeline.runner --mode smart")


def _re_evaluate_mock(zoo: AlphaZoo, cache_dir: str = None):
    """遍历所有 metric_path='mock' 的因子，用真实 Evaluator 重评估并写回。"""
    mock_entries = [e for e in zoo if e.metrics.get("metric_path") == "mock"]
    if not mock_entries:
        logger.info(" 没有 Mock 因子需要重评估。")
        return

    n_total = len(mock_entries)
    logger.info(f" 开始重评估 {n_total} 个 Mock 因子 ...")

    # 按 (stock_pool, holding_period) 分组，共享 Evaluator 减少重复加载
    from collections import defaultdict
    groups = defaultdict(list)
    for e in mock_entries:
        pool = e.stock_pool or "all_a"
        holding_period = e.horizon or 5
        groups[(pool, holding_period)].append(e)

    n_success = 0
    n_fail = 0

    from datetime import date, timedelta
    for (pool, holding_period), entries in groups.items():
        logger.info(f"  处理池 {pool}, holding_period={holding_period}d ({len(entries)} 个因子)...")
        try:
            provider = DataProvider(cache_dir=cache_dir)
            # BUG-10: 之前 end_date 硬编码 "2026-12-31" 是未来日期
            # (今天是 2026-06-02), 评估器拿不到数据, 用占位值. 改为动态查
            # DataProvider 的最后可用日期, 缺省回退到今天.
            try:
                end_date_str = provider.get_data_info().get(
                    "max_date", date.today().isoformat()
                )
            except Exception:
                end_date_str = date.today().isoformat()
            evaluator = Evaluator(
                data_provider=provider,
                universe=pool,
                start_date="2024-01-01",
                end_date=end_date_str,
                horizon=holding_period,
            )
            _ = evaluator.get_data_info()
        except Exception as e:
            logger.warning(f"  DataProvider 初始化失败 ({pool}): {e}")
            n_fail += len(entries)
            continue

        for entry in entries:
            try:
                new_entry = evaluator.evaluate(
                    formula=entry.expression,
                    zoo=None,
                    stock_pool=pool,
                    horizon=holding_period,
                )
                new_metrics = new_entry.metrics
                metric_path = new_metrics.get("metric_path", "mock")
                new_metrics["metric_path"] = "full" if metric_path == "full" else f"re_eval_{metric_path}"

                if zoo.update_entry_metrics(entry.id, new_metrics):
                    n_success += 1
                    if n_success % 50 == 0:
                        logger.info(f"    ... 已完成 {n_success}/{n_total}")
            except Exception as e:
                n_fail += 1
                logger.debug(f"  重评估失败: {entry.expression[:60]} | {e}")

    logger.info(f" 重评估完成: 成功 {n_success}, 失败 {n_fail}/{n_total}")
    if n_success > 0:
        logger.info(f"  建议重新运行 --zoo-stats 查看更新后的统计。")


def zoo_stats_cli():
    """CLI entry point: show F_zoo stats only."""
    parser = argparse.ArgumentParser(description="显示 F_zoo 因子库统计")
    parser.add_argument("--db", default="alpha_zoo.db", help="F_zoo 数据库路径")
    parser.add_argument("--re-evaluate", action="store_true",
                        help="重评估所有 Mock 因子并写回")
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="数据缓存目录")
    args = parser.parse_args()
    setup_logging()
    readonly = not args.re_evaluate
    zoo = AlphaZoo(args.db, readonly=readonly)
    if args.re_evaluate:
        _re_evaluate_mock(zoo, cache_dir=args.cache_dir)
    else:
        _show_zoo_stats(zoo)


if __name__ == "__main__":
    main()
