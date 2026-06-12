#!/usr/bin/env python3
"""批量管线评测 — 增量式多池子 × 多周期评估。

用法:
  python strategies/run_batch_pipeline.py --top-only     # 仅评估活跃+研究因子 (60个)
  python strategies/run_batch_pipeline.py --all          # 评估所有 417 个因子
  python strategies/run_batch_pipeline.py --pools csi500,hs300  # 指定池子
  python strategies/run_batch_pipeline.py --horizons 5,20       # 指定周期
  python strategies/run_batch_pipeline.py --fast                # fast_mode
  python strategies/run_batch_pipeline.py --resume              # 断点续跑

输出:
  output/pipeline/checkpoint_{config_key}.json   # 每个配置的检查点
  output/pipeline/cross_pool_stability.json       # 跨池稳定性报告
  自动写入 factor_registry.json (增量)
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

from qsearch.strategy._master import FactorCatalog
from qsearch.strategy._pipeline import MultiPoolPipeline, EvalConfig
from qsearch.strategy._registry import FactorRegistry
from qsearch.strategy._runner import run_mining, MiningConfig


# ── 配置 ──

POOLS = ["csi500", "hs300", "csi1000", "sz50"]
HORIZONS = [5, 20, 60]
CHECKPOINT_DIR = Path("output/pipeline")


def parse_args():
    parser = argparse.ArgumentParser(description="批量管线评测")
    parser.add_argument("--top-only", action="store_true", help="仅评估 active + research 因子")
    parser.add_argument("--all", action="store_true", help="评估所有因子")
    parser.add_argument("--pools", type=str, default=None, help="池子列表, 逗号分隔")
    parser.add_argument("--horizons", type=str, default=None, help="周期列表, 逗号分隔")
    parser.add_argument("--fast", action="store_true", help="fast_mode (跳过 OOS/ICDecay/LLM)")
    parser.add_argument("--resume", action="store_true", help="断点续跑 (跳过已有检查点的配置)")
    parser.add_argument("--checkpoint-every", type=int, default=10, help="每 N 个因子保存一次检查点")
    return parser.parse_args()


def get_top_factors(catalog: FactorCatalog) -> list:
    """获取活跃+研究中的因子。"""
    factors = []
    seen = set()
    for fd in catalog.factors.values():
        if fd.status.value in ("active", "research") and fd.name not in seen:
            factors.append(fd)
            seen.add(fd.name)
    # 按 Sharpe 降序排列
    factors.sort(key=lambda fd: -fd.best_sharpe)
    print(f"  Top-only 模式: {len(factors)} 个因子 (active={sum(1 for f in factors if f.status.value=='active')}, research={sum(1 for f in factors if f.status.value=='research')})")
    return factors


def build_eval_matrix(pools: list[str], horizons: list[int]) -> list[EvalConfig]:
    """构建评估矩阵。"""
    labels = {5: "短期", 20: "中期", 60: "长期"}
    matrix = []
    for pool in pools:
        for h in horizons:
            matrix.append(EvalConfig(pool=pool, horizon=h, label=labels.get(h, "")))
    return matrix


def get_checkpoint_path(config_key: str) -> Path:
    """检查点文件路径。"""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    return CHECKPOINT_DIR / f"checkpoint_{config_key}.json"


def load_checkpoint(config_key: str) -> set[str]:
    """加载已完成的因子名集合。"""
    path = get_checkpoint_path(config_key)
    if path.exists():
        with open(path) as f:
            return set(json.load(f).get("completed_names", []))
    return set()


def save_checkpoint(config_key: str, completed: set[str]):
    """保存检查点。"""
    path = get_checkpoint_path(config_key)
    with open(path, "w") as f:
        json.dump({
            "config_key": config_key,
            "completed_names": sorted(completed),
            "completed_count": len(completed),
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }, f, indent=2, ensure_ascii=False)


def run_single_config(factors: list, pool: str, horizon: int, fast_mode: bool, completed: set[str]):
    """运行一个配置下的所有 pending 因子。"""
    config_key = f"{pool}h{horizon}"
    label = {5: "短期", 20: "中期", 60: "长期"}.get(horizon, "")

    pending = [f for f in factors if f.name not in completed]

    if not pending:
        print(f"  [{config_key}] ✅ 全部已完成 ({len(factors)} factors)")
        return []

    print(f"\n{'='*70}")
    print(f"  [{config_key}] {label} — pool={pool}, horizon={horizon}")
    print(f"  Pending: {len(pending)}/{len(factors)} factors")
    print(f"{'='*70}")

    config = MiningConfig(
        name=f"batch_{config_key}",
        pool=pool, horizon=horizon,
        fast_mode=fast_mode, force_oos=False,
        write_to_zoo=False, verbose=True,
    )

    results = run_mining(
        [(f.name, f.expr) for f in pending],
        config=config,
    )

    return results


def run_pipeline(args):
    """主管线运行逻辑。"""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    pools = args.pools.split(",") if args.pools else POOLS
    horizons = [int(h) for h in args.horizons.split(",")] if args.horizons else HORIZONS

    print(f"  Pools: {pools}")
    print(f"  Horizons: {horizons}")
    print(f"  Fast mode: {args.fast}")
    print(f"  Resume: {args.resume}")

    # 1. 发现因子
    print("\n" + "=" * 70)
    print("  Step 1: 发现因子")
    print("=" * 70)
    catalog = FactorCatalog()
    catalog.discover().classify_all()

    # 更新状态时使用 registry
    registry = FactorRegistry()

    # 2. 过滤因子
    if args.top_only:
        factors = get_top_factors(catalog)
    elif args.all:
        factors = [fd for fd in catalog.factors.values()
                   if fd.status.value not in ("deprecated", "harmful")]
        # 跳过有害和失效
        print(f"  跳过 deprecated({sum(1 for f in catalog.factors.values() if f.status.value=='deprecated')}) + harmful({sum(1 for f in catalog.factors.values() if f.status.value=='harmful')}) 因子")
        print(f"  共 {len(factors)} 个因子")
    else:
        # 默认: top-only
        factors = get_top_factors(catalog)

    if not factors:
        print("  ❌ 没有需要评估的因子")
        return

    # 3. 构建评估矩阵
    print(f"\n{'='*70}")
    print("  Step 2: 评估矩阵")
    print("=" * 70)
    eval_matrix = build_eval_matrix(pools, horizons)
    print(f"  共 {len(eval_matrix)} 个配置:")
    for ec in eval_matrix:
        total = len(factors)
        if args.resume:
            completed = load_checkpoint(ec.key)
            pending = total - len(completed)
            status = f"completed={len(completed)} pending={pending}"
        else:
            pending = total
            status = f"pending={pending}"
        print(f"    {ec.key:<15} {ec.label:<6} {status}")

    # 4. 逐配置运行
    print(f"\n{'='*70}")
    print("  Step 3: 开始评测")
    print("=" * 70)
    start_time = time.time()
    total_processed = 0

    for ec in eval_matrix:
        completed = load_checkpoint(ec.key) if args.resume else set()
        results = run_single_config(factors, ec.pool, ec.horizon, args.fast, completed)

        # 写入 registry
        for r in results:
            if r.error is None:
                registry.update(r, pool=ec.pool, horizon=ec.horizon, group="pipeline_batch")
                completed.add(r.name)
                total_processed += 1

        # 保存检查点
        save_checkpoint(ec.key, completed)
        print(f"  [{ec.key}] 完成: {len(results)} results, 累计 {len(completed)}/{len(factors)}")

    elapsed = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"  管线运行完成")
    print(f"  处理因子: {total_processed}")
    print(f"  运行时间: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"{'='*70}")

    # 5. 生成跨池稳定性报告
    print(f"\n{'='*70}")
    print("  Step 4: 跨池稳定性分析")
    print("=" * 70)

    # 加载更新的 registry
    registry = FactorRegistry()
    coverage = registry.coverage()

    cross_pool = {}
    for item in coverage:
        name = item["name"]
        if name not in cross_pool:
            cross_pool[name] = []
        cross_pool[name].append(item)

    stable_factors = []
    for name, evals in cross_pool.items():
        if len(evals) >= 2:
            sharpes = [e["sharpe"] for e in evals]
            ic_vals = [abs(e["rank_ic"]) for e in evals]
            import statistics
            sharpe_std = statistics.stdev(sharpes) if len(sharpes) >= 2 else 0
            avg_sharpe = sum(sharpes) / len(sharpes)
            avg_ic = sum(ic_vals) / len(ic_vals)
            stability = 1.0 / (1.0 + sharpe_std) if sharpe_std > 0 else 10.0
            stable_factors.append({
                "name": name,
                "avg_sharpe": round(avg_sharpe, 4),
                "avg_ic": round(avg_ic, 6),
                "sharpe_std": round(sharpe_std, 4),
                "stability": round(stability, 4),
                "configs": len(evals),
            })

    stable_factors.sort(key=lambda x: -x["stability"])

    stability_report = {
        "generated_at": datetime.now().isoformat(),
        "total_factors": len(cross_pool),
        "multi_config_factors": len(stable_factors),
        "top_stable": stable_factors[:20],
    }

    stability_path = CHECKPOINT_DIR / "cross_pool_stability.json"
    with open(stability_path, "w") as f:
        json.dump(stability_report, f, indent=2, ensure_ascii=False)

    print(f"  跨池稳定性报告已保存: {stability_path}")
    print(f"  多配置因子: {len(stable_factors)}")
    if stable_factors:
        print(f"\n  Top 10 最稳定因子:")
        for i, sf in enumerate(stable_factors[:10], 1):
            print(f"    {i:>2}. {sf['name']:<30s}  avg_sharpe={sf['avg_sharpe']:+.3f}  stability={sf['stability']:.2f}  configs={sf['configs']}")


if __name__ == "__main__":
    args = parse_args()

    if not (args.top_only or args.all):
        args.top_only = True  # 默认 top-only

    run_pipeline(args)
