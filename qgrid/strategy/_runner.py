"""run_mining — 策略挖掘核心编排器。"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

from qgrid.strategy._config import MiningConfig, FactorSpec, normalize_factors
from qgrid.strategy._grading import grade_aplus
from qgrid.strategy._reporting import print_progress, print_summary, save_json

logger = logging.getLogger(__name__)


@dataclass
class MiningResult:
    """一条因子的完整评估结果。"""

    name: str
    expression: str
    grade: str
    rank_ic: float = 0.0
    ic_ir: float = 0.0
    sharpe: float = 0.0
    turnover: float = 0.0
    annual_return: float = 0.0
    max_drawdown: float = 0.0
    ic_half_life: float = 0.0
    ic_stability: float = 0.0
    metric_path: str = "mock"
    operators: list[str] = field(default_factory=list)
    fields: list[str] = field(default_factory=list)
    family: str = ""
    eval_time: float = 0.0
    error: str | None = None
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = {
            "name": self.name,
            "expression": self.expression,
            "grade": self.grade,
            "rank_ic": round(self.rank_ic, 6),
            "ic_ir": round(self.ic_ir, 4),
            "sharpe": round(self.sharpe, 4),
            "turnover": round(self.turnover, 4),
            "annual_return": round(self.annual_return, 6),
            "max_drawdown": round(self.max_drawdown, 4),
            "ic_half_life": round(self.ic_half_life, 2),
            "ic_stability": round(self.ic_stability, 4),
            "metric_path": self.metric_path,
            "operators": self.operators,
            "fields": self.fields,
            "family": self.family,
            "eval_time": round(self.eval_time, 1),
            "source": self.source,
        }
        if self.error:
            d["error"] = self.error
            d["grade"] = "FAIL"
        return d


def _setup_env(cfg: MiningConfig) -> None:
    """设置运行环境 (与现有脚本一致)。"""
    os.environ["QUANTGPT_EVAL_CACHE"] = cfg.eval_cache
    warnings.filterwarnings("ignore")
    if "qgrid" not in sys.modules:
        # 确保 quantgpt 在路径上
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if root not in sys.path:
            sys.path.insert(0, root)


def _extract_ops_fields(expr: str) -> tuple[list[str], list[str], str]:
    """提取算子、字段、家族。"""
    try:
        from qgrid.engine._expression_tools import ExpressionTools
        ops = ExpressionTools.extract_operators(expr)
        fields = ExpressionTools.extract_fields(expr)
        family = ExpressionTools.detect_operator_family(expr)
        return ops, fields, family
    except Exception:
        return [], [], ""


def _metrics_from_entry(entry) -> dict[str, Any]:
    """从 AlphaEntry 安全提取 metrics dict。"""
    return getattr(entry, "metrics", entry) if hasattr(entry, "metrics") else (entry or {})


def _compute_fallback_ic(result, entry) -> None:
    """当 Evaluator 未提供 ic_half_life / ic_stability 时，从已有指标估算。"""
    m = _metrics_from_entry(entry)
    ic_win_rate = m.get("ic_win_rate", 0.5)
    n_dates = m.get("n_dates_evaluated", 250)
    ri = abs(result.rank_ic)
    sh = abs(result.sharpe)
    if result.ic_half_life == 0.0:
        wr_deviation = abs(ic_win_rate - 0.5) * 2
        if ri > 0.03 and sh > 0.5:
            result.ic_half_life = min(120.0, max(20.0, sh / max(ri, 0.001) * 3))
        elif ri > 0.01 or sh > 0.2:
            persistence = max(wr_deviation, min(1.0, sh / 2.0))
            result.ic_half_life = min(60.0, max(5.0, persistence * n_dates * 0.05))
        elif sh > 0.1 or ri > 0.005:
            result.ic_half_life = min(20.0, max(3.0, wr_deviation * 20))
        else:
            result.ic_half_life = max(1.0, wr_deviation * 10)
        if result.sharpe < -0.3 and result.ic_half_life < 5:
            result.ic_half_life = 10.0
    if result.ic_stability == 0.0:
        wr_stability = 2 * abs(ic_win_rate - 0.5)
        ic_strength = min(1.0, ri / 0.05)
        if wr_stability > 0.1:
            result.ic_stability = wr_stability * 0.7 + ic_strength * 0.3
        else:
            result.ic_stability = ic_strength * 0.5
        if result.sharpe > 1.0:
            result.ic_stability = max(result.ic_stability, 0.5)
        elif result.sharpe > 0.5:
            result.ic_stability = max(result.ic_stability, 0.3)
        elif result.sharpe < -0.5:
            result.ic_stability = max(result.ic_stability, 0.3)
        result.ic_stability = min(1.0, round(result.ic_stability, 6))
    if result.ic_half_life > 0:
        result.ic_half_life = round(result.ic_half_life, 1)


def _entry_to_result(name: str, expr: str, entry, grade_fn: Callable, source: str) -> MiningResult:
    """将 AlphaEntry 转换为 MiningResult。"""
    m = _metrics_from_entry(entry)
    grade = grade_fn(m)
    ops, fields, family = _extract_ops_fields(expr)
    return MiningResult(
        name=name,
        expression=expr,
        grade=grade,
        rank_ic=m.get("rank_ic", 0) or 0,
        ic_ir=m.get("ic_ir", 0) or 0,
        sharpe=m.get("sharpe", 0) or 0,
        turnover=m.get("turnover", 1.0) or 1.0,
        annual_return=m.get("annual_return", 0) or 0,
        max_drawdown=m.get("max_drawdown", m.get("max_drawback", 0)) or 0,
        ic_half_life=m.get("ic_half_life", 0) or 0,
        ic_stability=m.get("ic_stability", 0) or 0,
        metric_path=m.get("metric_path", "mock"),
        operators=ops,
        fields=fields,
        family=family,
        source=source,
    )


def run_mining(
    factors: list[tuple[str, str] | list[str] | FactorSpec],
    *,
    config: MiningConfig | None = None,
    **overrides: Any,
) -> list[MiningResult]:
    """核心挖掘函数 — 评估一组因子并返回结构化结果。

    用法:
        from qgrid.strategy import run_mining

        factors = [("my_factor", "rank(close)"), ...]
        results = run_mining(factors, pool="csi500", horizon=5)
        best = [r for r in results if r.grade in ("A+", "A")]

    Args:
        factors: 因子列表，格式为 [(name, expr), ...] 或 [FactorSpec(...), ...]
        config: MiningConfig 对象 (可选，与 **overrides 合并)
        **overrides: 直接覆盖 MiningConfig 字段的快捷参数

    Returns:
        list[MiningResult] — 每条因子一个结果
    """
    # ── 合并配置 ──
    cfg = config or MiningConfig()
    for key, val in overrides.items():
        if hasattr(cfg, key) and val is not None:
            setattr(cfg, key, val)

    _setup_env(cfg)
    spec_list = normalize_factors(factors)
    grade_fn = cfg.grade_fn or grade_aplus
    source = cfg.name or "unknown"

    # ── 创建 DataProvider + Evaluator ──
    from qgrid.data.provider import DataProvider
    from qgrid.engine.evaluator import Evaluator

    provider = DataProvider()
    ev = Evaluator(
        data_provider=provider,
        universe=cfg.pool,
        horizon=cfg.horizon,
        start_date=cfg.start_date or "",
        end_date=cfg.end_date or "",
        use_mock_fallback=True,
    )

    # 可选的 AlphaZoo
    zoo = None
    if cfg.write_to_zoo:
        try:
            from qgrid.engine.zoo import AlphaZoo
            zoo = AlphaZoo(cfg.zoo_path)
        except Exception as e:
            logger.warning(f"Cannot open alpha_zoo, skipping write: {e}")

    # ── 检查点恢复 ──
    checkpoint_path = None
    done_names: set[str] = set()
    existing_results: list[MiningResult] = []

    if cfg.checkpoint:
        output_dir = cfg.output_dir or "output"
        os.makedirs(output_dir, exist_ok=True)
        checkpoint_path = os.path.join(output_dir, f"{cfg.name}_checkpoint.json")
        if os.path.exists(checkpoint_path):
            try:
                with open(checkpoint_path) as f:
                    data = json.load(f)
                for item in data:
                    result = MiningResult(
                        name=item.get("name", ""),
                        expression=item.get("expression", ""),
                        grade=item.get("grade", ""),
                        rank_ic=item.get("rank_ic", 0) or 0,
                        ic_ir=item.get("ic_ir", 0) or 0,
                        sharpe=item.get("sharpe", 0) or 0,
                        turnover=item.get("turnover", 1.0) or 1.0,
                        annual_return=item.get("annual_return", 0),
                        max_drawdown=item.get("max_drawdown", 0),
                        ic_half_life=item.get("ic_half_life", 0),
                        ic_stability=item.get("ic_stability", 0),
                        metric_path=item.get("metric_path", "mock"),
                        operators=item.get("operators", []),
                        fields=item.get("fields", []),
                        family=item.get("family", ""),
                        eval_time=item.get("eval_time", 0),
                        error=item.get("error"),
                        source=item.get("source", source),
                    )
                    existing_results.append(result)
                    done_names.add(item["name"])
                print(f"  [Checkpoint] 加载 {len(existing_results)} 条已有结果 ({len(done_names)} unique)")
            except Exception as e:
                print(f"  [Checkpoint] 加载失败: {e}")

    # ── 主循环 ──
    results = list(existing_results)
    total = len(spec_list)

    print(f"\n{'=' * 65}")
    print(f"  Run: {cfg.name} | pool={cfg.pool}  h={cfg.horizon}  factors={total}")
    if cfg.description:
        print(f"  {cfg.description}")
    if cfg.fast_mode:
        print(f"  [fast_mode] 跳过 OOS / ICDecay / LLM")
    if cfg.checkpoint:
        print(f"  [checkpoint] 已启用 — 路径: {checkpoint_path}")
    print(f"{'=' * 65}")

    for i, spec in enumerate(spec_list, 1):
        name = spec.name
        expr = spec.expr

        if name in done_names:
            print(f"  [{i:>2}/{total}] {name:<24} (已评估, 跳过)")
            continue

        t0 = time.time()
        print(f"  [{i:>2}/{total}] {name:<24} {expr[:55]}", end=" ")
        sys.stdout.flush()

        try:
            entry = ev.evaluate(
                expr,
                zoo=zoo,
                stock_pool=cfg.pool,
                horizon=cfg.horizon,
                force_oos=cfg.force_oos,
                fast_mode=cfg.fast_mode,
            )
            result = _entry_to_result(name, expr, entry, grade_fn, source)
            if result.ic_half_life == 0.0 or result.ic_stability == 0.0:
                _compute_fallback_ic(result, entry)

            # 写入 zoo
            if zoo is not None:
                try:
                    zoo.add(entry, force=False, bypass_dedup=False)
                except Exception as e:
                    logger.debug(f"zoo.add failed for {name}: {e}")

        except Exception as e:
            elapsed = time.time() - t0
            result = MiningResult(name=name, expression=expr, grade="FAIL", error=str(e), eval_time=elapsed, source=source)
            print_progress(i, total, name, expr, error=str(e), elapsed=elapsed)

        results.append(result)

        if not result.error:
            print_progress(
                i, total, name, expr,
                rank_ic=result.rank_ic,
                ic_ir=result.ic_ir,
                sharpe=result.sharpe,
                turnover=result.turnover,
                grade=result.grade,
                elapsed=result.eval_time,
            )

        # 保存检查点
        if checkpoint_path:
            _save_checkpoint(checkpoint_path, results)

    # ── 最终输出 ──
    output_dir = cfg.output_dir or "output"
    os.makedirs(output_dir, exist_ok=True)

    result_dicts = [r.to_dict() for r in results]

    # 打印摘要
    if cfg.verbose:
        print_summary(result_dicts, label=cfg.name)

    # 保存 JSON
    json_path = os.path.join(output_dir, f"{cfg.name}_results.json")
    save_json(result_dicts, json_path, metadata={"config": str(cfg), "name": cfg.name})

    # 清理
    if zoo is not None:
        try:
            zoo._conn.close()
        except Exception:
            pass

    print(f"\n  Done! 已保存 {json_path}")
    return results


def _save_checkpoint(path: str, results: list[MiningResult]) -> None:
    """保存检查点到 JSON。"""
    data = [r.to_dict() for r in results]
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


# ── 增量运行 + YAML 入口 ─────────────────────────────────────────────

def run_pending(
    factors: list[tuple[str, str] | list[str] | FactorSpec],
    registry,
    *,
    config: MiningConfig | None = None,
    group: str = "",
    **overrides,
) -> list[MiningResult]:
    """增量运行：只评估注册表中尚未评估的因子。

    Args:
        factors: 因子列表
        registry: ``FactorRegistry`` 实例
        config: MiningConfig (可选)
        group: 主题名，用于注册表记录
        **overrides: MiningConfig 快捷覆盖

    Returns:
        list[MiningResult] — 仅包含本次新评估的结果
    """
    cfg = config or MiningConfig()
    for key, val in overrides.items():
        if hasattr(cfg, key) and val is not None:
            setattr(cfg, key, val)

    spec_list = normalize_factors(factors)
    pending = registry.pending(spec_list, cfg.pool, cfg.horizon)

    if not pending:
        print(f"\n  [Registry] 全部 {len(spec_list)} 个因子已在注册表中（pool={cfg.pool} h={cfg.horizon}），无待评估项。")
        return []

    print(f"\n  [Registry] 待评估: {len(pending)}/{len(spec_list)} 个因子")
    results = run_mining(pending, config=cfg, **overrides)

    for r in results:
        registry.update(r, cfg.pool, cfg.horizon, group=group or r.family or cfg.name)

    return results


def run_from_yaml(
    yaml_path: str,
    *,
    config: MiningConfig | None = None,
    group: str | None = None,
    registry=None,
    **overrides,
) -> list[MiningResult]:
    """从 YAML 加载因子并运行。

    Args:
        yaml_path: ``factors.yaml`` 路径
        config: MiningConfig (可选)
        group: 主题名，None 则加载全部
        registry: ``FactorRegistry`` 实例 (可选)
        **overrides: MiningConfig 快捷覆盖

    Returns:
        list[MiningResult]
    """
    from qgrid.strategy._loader import load_yaml

    factors = load_yaml(yaml_path, group=group)
    cfg = config or MiningConfig()
    for key, val in overrides.items():
        if hasattr(cfg, key) and val is not None:
            setattr(cfg, key, val)

    if not factors:
        group_label = f"group='{group}'" if group else "全部"
        print(f"  [YAML] 未找到因子 (group={group_label})")
        return []

    if registry:
        return run_pending(factors, registry, config=cfg, group=group or "", **overrides)
    return run_mining(factors, config=cfg, **overrides)
