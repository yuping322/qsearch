"""
CrossSeedPrior 单元测试

运行:
  python -m pytest tests/test_cross_seed_prior.py -v
  python tests/test_cross_seed_prior.py   # 直接运行
"""

import sys
import re

import numpy as np

from qsearch.engine.zoo import AlphaZoo, AlphaEntry
from qsearch.engine._family_balancer import FamilyBalancer
from qsearch.engine._cross_seed_prior import CrossSeedPrior, FamilyPrior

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


def make_entry(expr, family, rank_ic, fields=None, operators=None, depth=2):
    """Helper: 创建测试用 AlphaEntry。"""
    norm = expr.replace(" ", "")
    e = AlphaEntry(
        expression=expr,
        normalized_expr=norm,
        operators=operators or ["rank"],
        fields=fields or ["close", "vwap"],
        operator_family=family,
        subtree_hashes=[f"sh_{norm[:10]}_{i}" for i in range(3)],
        nesting_depth=depth,
    )
    e.metrics["rank_ic"] = rank_ic
    e.metrics["ic_ir"] = rank_ic * 10 + 0.1
    e.metrics["sharpe"] = 0.5
    e.metrics["turnover"] = 0.3
    # Bypass zoo.add()'s mock/OOS gates: tests inject entries directly into
    # CrossSeedPrior's analysis, so the metric_path is irrelevant — mark
    # them as "l0_only" so the strict OOS gate (n_dates >= 60) is skipped.
    e.metrics["metric_path"] = "l0_only"
    e.metrics["n_stocks_evaluated"] = 100
    e.metrics["n_dates_evaluated"] = 50
    return e


# ════════════════════════════════════════════
# Test 1: Empty / near-empty Zoo
# ════════════════════════════════════════════
def test_empty_zoo_returns_none():
    print("\n" + "=" * 60)
    print("  Test 1: 空 Zoo / 条目不足时 from_zoo 返回 None")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    prior = CrossSeedPrior.from_zoo(zoo)
    check("空 Zoo → None", prior is None)

    # 只有 1 个条目
    zoo.add(make_entry("rank(close)", "ts_rank", 0.03))
    prior = CrossSeedPrior.from_zoo(zoo)
    check("1 个条目 → None (需 >= 3)", prior is None)

    # 只有 2 个条目
    zoo.add(make_entry("rank(vwap)", "ts_rank", 0.04))
    prior = CrossSeedPrior.from_zoo(zoo)
    check("2 个条目 → None (需 >= 3)", prior is None)


# ════════════════════════════════════════════
# Test 2: Basic prior generation
# ════════════════════════════════════════════
def test_basic_prior_generation():
    print("\n" + "=" * 60)
    print("  Test 2: 基础先验生成")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    # 3 个家族 × 5 个条目 = 15, 混合成功/失败
    families = ["ts_corr", "ts_rank", "ts_delta"]
    for i in range(15):
        fam = families[i % 3]
        ic = 0.03 if i % 3 != 0 else -0.01  # 2/3 成功, 1/3 失败
        e = make_entry(
            f"rank(close_{i} / vwap_{i} - 1)",
            fam, ic,
            fields=["close", "vwap", "volume"],
            operators=["rank", "ts_mean"],
            depth=2 + (i % 3),
        )
        zoo.add(e)

    fb = FamilyBalancer(max_per_family=30)
    prior = CrossSeedPrior.from_zoo(zoo, family_balancer=fb)

    check("先验不为空", prior is not None)
    check("至少 3 个家族", len(prior.family_priors) >= 3)
    check("有 top_templates", len(prior.top_templates) > 0)

    # 验证家族统计
    for fam in families:
        fp = prior.get_family_prior(fam)
        check(f"家族 {fam} 有先验", fp is not None)
        if fp:
            check(f"  {fam}.success_rate 在 [0,1]", 0 <= fp.success_rate <= 1)
            check(f"  {fam}.avg_rank_ic 合理", -0.1 <= fp.avg_rank_ic <= 0.1)
            check(f"  {fam}.best_depth_min >= 1", fp.best_depth_min >= 1)
            check(f"  {fam}.best_depth_max >= {fp.best_depth_min}",
                  fp.best_depth_max >= fp.best_depth_min)
            check(f"  {fam}.common_fields 非空", len(fp.common_fields) > 0)
            check(f"  {fam}.common_operators 非空", len(fp.common_operators) > 0)
            check(f"  {fam}.saturation_ratio 在 [0,1]",
                  0 <= fp.saturation_ratio <= 1)
            check(f"  {fam}.recommended_budget >= 1",
                  fp.recommended_budget >= 1)

    # 验证成功率差异: ts_corr (2/5=0.4) vs ts_rank (4/5=0.8)
    # 注意: success_threshold = 0.02
    # entry0 (i=0, ts_corr): ic=-0.01 → fail
    # entry1 (i=1, ts_rank): ic=0.03 → success
    # entry2 (i=2, ts_delta): ic=0.03 → success
    # entry3 (i=3, ts_corr): ic=0.03 → success
    # entry4 (i=4, ts_rank): ic=-0.01 → fail
    # entry5 (i=5, ts_delta): ic=0.03 → success
    # entry6 (i=6, ts_corr): ic=0.03 → success
    # entry7 (i=7, ts_rank): ic=0.03 → success
    # entry8 (i=8, ts_delta): ic=-0.01 → fail
    # entry9 (i=9, ts_corr): ic=-0.01 → fail
    # entry10 (i=10, ts_rank): ic=0.03 → success
    # entry11 (i=11, ts_delta): ic=0.03 → success
    # entry12 (i=12, ts_corr): ic=0.03 → success
    # entry13 (i=13, ts_rank): ic=0.03 → success
    # entry14 (i=14, ts_delta): ic=0.03 → success
    # ts_corr: 3 success / 5 = 0.6
    # ts_rank: 4 success / 5 = 0.8
    # ts_delta: 4 success / 5 = 0.8
    ts_corr_fp = prior.get_family_prior("ts_corr")
    ts_rank_fp = prior.get_family_prior("ts_rank")
    if ts_corr_fp and ts_rank_fp:
        check("ts_rank 成功率高于 ts_corr",
              ts_rank_fp.success_rate >= ts_corr_fp.success_rate)

    # 验证 top_templates
    check(f"top_templates 包含成功因子: {prior.top_templates[0][:30]}",
          "rank" in prior.top_templates[0])


# ════════════════════════════════════════════
# Test 3: Dead-end patterns
# ════════════════════════════════════════════
def test_dead_end_patterns():
    print("\n" + "=" * 60)
    print("  Test 3: 死角子树模式检测")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")

    # 成功因子 (IC > 0.02): hash_x 和 hash_y
    for i in range(5):
        e = make_entry(f"rank(good_{i})", "ts_rank", 0.05,
                       operators=["rank", "ts_mean"])
        if i == 0:
            e.subtree_hashes = [f"success_hash_{j}" for j in range(3)]
        zoo.add(e)

    # 失败因子 (IC <= 0.02): hash_z 出现在多个失败中且不在成功中
    for i in range(4):
        e = make_entry(f"rank(bad_{i})", "ts_corr", -0.01,
                       operators=["rank", "ts_corr"])
        if i < 3:
            e.subtree_hashes = [f"dead_end_hash_{j}" for j in range(3)]
        else:
            e.subtree_hashes = [f"other_fail_{j}" for j in range(3)]
        zoo.add(e)

    prior = CrossSeedPrior.from_zoo(zoo)
    check("先验不为空", prior is not None)

    if prior:
        # dead_end_hash_j 出现在 >=2 次失败且不在成功中
        check("发现死角子哈希", len(prior.dead_end_hashes) > 0)
        check("dead_end_hash_0 被识别为死角",
              prior.is_dead_end("dead_end_hash_0"))
        check("success_hash 不是死角",
              not prior.is_dead_end("success_hash_0"))
        # 没有死在失败因子的 hash (只出现 1 次)
        check("other_fail_hash 不是死角",
              not prior.is_dead_end("other_fail_hash_0"))


# ════════════════════════════════════════════
# Test 4: Field co-occurrence
# ════════════════════════════════════════════
def test_field_cooccurrence():
    print("\n" + "=" * 60)
    print("  Test 4: 字段共现模式")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")

    for i in range(10):
        e = make_entry(f"rank(close_{i} / vwap_{i})", "ts_rank", 0.03,
                       fields=["close", "vwap"])
        zoo.add(e)

    prior = CrossSeedPrior.from_zoo(zoo)
    check("先验不为空", prior is not None)

    if prior:
        suggestions = prior.get_field_suggestions("close")
        check("close 的共现建议不为空", len(suggestions) > 0)
        if suggestions:
            field, freq = suggestions[0]
            check(f"共现字段存在: {field}", len(field) > 0)
            check(f"共现频率 > 0: {freq:.2f}", freq > 0)


# ════════════════════════════════════════════
# Test 5: LLM context dict
# ════════════════════════════════════════════
def test_llm_context_dict():
    print("\n" + "=" * 60)
    print("  Test 5: LLM 上下文字典生成")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    for i in range(10):
        e = make_entry(f"rank(close_{i} / vwap_{i})", "ts_rank", 0.03,
                       fields=["close", "vwap"],
                       operators=["rank", "ts_mean"])
        zoo.add(e)

    prior = CrossSeedPrior.from_zoo(zoo)
    ctx = prior.to_context_dict()

    expected_keys = [
        "cross_seed_family_stats",
        "cross_seed_templates",
        "cross_seed_avg_depth",
        "cross_seed_avg_window",
        "cross_seed_num_entries",
    ]
    for key in expected_keys:
        check(f"上下文含 {key}", key in ctx)

    check("family_stats 含成功率和 avg_IC",
          "%" in ctx["cross_seed_family_stats"])
    check("avg_depth 是数字",
          re.match(r'^\d+\.\d$', ctx["cross_seed_avg_depth"]))
    check("num_entries 匹配",
          ctx["cross_seed_num_entries"] == "10")

    meta = prior.dump_meta()
    check("dump_meta 含 num_families", "num_families" in meta)
    check("dump_meta 含 num_templates", "num_templates" in meta)
    check("dump_meta 含 generated_at", "generated_at" in meta)


# ════════════════════════════════════════════
# Test 6: Related families
# ════════════════════════════════════════════
def test_related_families():
    print("\n" + "=" * 60)
    print("  Test 6: 相关家族检索")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    # ts_corr × 8 (其中 6 个成功)
    for i in range(8):
        e = make_entry(f"rank(corr_{i})", "ts_corr", 0.04 if i < 6 else -0.01)
        zoo.add(e)
    # ts_rank × 6 (其中 4 个成功)
    for i in range(6):
        e = make_entry(f"rank(rank_{i})", "ts_rank", 0.03 if i < 4 else -0.01)
        zoo.add(e)
    # ts_delta × 4 (其中 1 个成功)
    for i in range(4):
        e = make_entry(f"rank(delta_{i})", "ts_delta", 0.02 if i < 1 else -0.01)
        zoo.add(e)

    prior = CrossSeedPrior.from_zoo(zoo)
    check("先验不为空", prior is not None)

    if prior:
        # ts_corr 关系最密切的应该是 ts_rank (因为它成功率接近)
        related = prior.get_related_families("ts_corr", top_k=3)
        check("返回 >= 2 个相关家族", len(related) >= 2)
        check("不包含自身", "ts_corr" not in related)

        # ts_delta 相关 fam (它自身成功率低, fields 不同)
        related_delta = prior.get_related_families("ts_delta")
        check("ts_delta 也有相关家族", len(related_delta) > 0)
        check("不包含自身", "ts_delta" not in related_delta)

        # 未知家族
        related_unknown = prior.get_related_families("unknown_family")
        check("未知家族也能返回全局相关",
              len(related_unknown) > 0)

    # 多家族先验排序
    sorted_fps = sorted(prior.family_priors.values(),
                        key=lambda fp: -fp.success_rate)
    check("ts_corr 成功率最高 (6/8=0.75)",
          sorted_fps[0].family == "ts_corr")
    check("ts_delta 成功率最低 (1/4=0.25)",
          sorted_fps[-1].family == "ts_delta")


# ════════════════════════════════════════════
# Test 7: Saturation-aware budget
# ════════════════════════════════════════════
def test_saturation_budget():
    print("\n" + "=" * 60)
    print("  Test 7: 饱和度感知的推荐预算")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")

    # ts_corr: 填满到接近饱和 (limit=30, from file DEFAULT_FAMILY_LIMITS)
    fb = FamilyBalancer(max_per_family=30)
    for i in range(28):
        e = make_entry(f"rank(corr_{i})", "ts_corr", 0.04,
                       operators=["rank", "ts_corr"])
        zoo.add(e)

    # ts_rank: 少量, 高成功率
    for i in range(5):
        e = make_entry(f"rank(rank_{i})", "ts_rank", 0.04,
                       operators=["rank", "ts_rank"])
        zoo.add(e)

    prior = CrossSeedPrior.from_zoo(zoo, family_balancer=fb)
    check("先验不为空", prior is not None)

    if prior:
        ts_corr_fp = prior.get_family_prior("ts_corr")
        check(f"ts_corr: 饱和度高: {ts_corr_fp.saturation_ratio:.0%}",
              ts_corr_fp.saturation_ratio > 0.8)
        check(f"ts_corr: 推荐预算低: {ts_corr_fp.recommended_budget}",
              ts_corr_fp.recommended_budget <= 3)

        ts_rank_fp = prior.get_family_prior("ts_rank")
        check(f"ts_rank: 饱和度低: {ts_rank_fp.saturation_ratio:.0%}",
              ts_rank_fp.saturation_ratio < 0.5)
        check(f"ts_rank: 推荐预算高: {ts_rank_fp.recommended_budget}",
              ts_rank_fp.recommended_budget >= 4)


# ════════════════════════════════════════════
# Main
# ════════════════════════════════════════════
if __name__ == "__main__":
    test_empty_zoo_returns_none()
    test_basic_prior_generation()
    test_dead_end_patterns()
    test_field_cooccurrence()
    test_llm_context_dict()
    test_related_families()
    test_saturation_budget()

    print(f"\n{'=' * 60}")
    print(f"  结果: {PASS} 通过, {FAIL} 失败")
    print(f"{'=' * 60}")
    sys.exit(0 if FAIL == 0 else 1)
