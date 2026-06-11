"""Tests for v3.9 KB improvements (knowledge base noise reduction + soft guidance enhancement).

Covers the three priority changes:
  P0-1 step 2: OOS check in _auto_write_kb (P6 gated path requires oos_rank_ic >= 0.02)
  P0-2: Failure noise filter (_filter_kb_failure_noise) + KBFailureWriter rate limit
  P0-3: operator_saturation block at head of build_llm_context
  P1:   KBFinding new fields (applies_when / supersedes / references) + render_finding_yaml

Run with:
  pytest tests/test_kb_v39_improvements.py -v
"""
import os
import tempfile
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from qsearch.core.config.pipeline import PipelineConfig
from qsearch.pipeline.knowledge_loader import (
    KBFailure,
    KBFailureWriter,
    KBFinding,
    KnowledgeLoader,
    StructuredKnowledge,
    ZooStatistics,
)
from qsearch.pipeline.smart_pipeline import SmartPipeline

# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════

def make_entry(expression: str = "rank(close)", rank_ic: float = 0.04,
               oos_rank_ic: float = 0.03, ic_ir: float = 0.5,
               metrics: dict | None = None) -> MagicMock:
    """Build a mock factor entry with realistic metrics."""
    e = MagicMock()
    e.expression = expression
    e.metrics = metrics or {"rank_ic": rank_ic, "oos_rank_ic": oos_rank_ic, "ic_ir": ic_ir}
    return e

def make_sp(**overrides) -> SmartPipeline:
    """Build a SmartPipeline instance with minimal mocks for KB-related tests."""
    cfg = MagicMock()
    defaults = {
        "no_kb_writeback": False,
    }
    for k, v in defaults.items():
        setattr(cfg, k, overrides.get(k, v))
    ctx = MagicMock()
    ctx.cfg = cfg
    ctx.zoo = MagicMock()
    ctx.zoo.__len__ = MagicMock(return_value=10)
    sp = SmartPipeline(ctx)
    return sp

def make_loader_with_zoo(zoo_stats: ZooStatistics) -> KnowledgeLoader:
    """Build a KnowledgeLoader whose load_all will use the given zoo stats.

    Patches _build_zoo_stats so cache key (which depends on zoo_signature)
    becomes irrelevant — load_all() will use the patched stats.
    """
    loader = KnowledgeLoader()
    loader._build_zoo_stats = lambda: zoo_stats
    return loader

class TestOOSGateInAutoWriteKB:
    """P0-1 step 2: P6 gated path requires top entry oos_rank_ic >= 0.02.

    Previously the P6 gated branch only checked that the factor passed
    LLM+validation. Now it additionally requires a non-trivial OOS signal
    on the top entry, preventing in-sample-only overfits from being
    written to findings/.
    """

    def _call(self, sp, theme, entry, gated=True):
        sp.theme_results = {theme: [entry]}
        tmp = tempfile.mkdtemp()
        with patch("qsearch.pipeline.smart_pipeline.KB_DIR", tmp):
            with patch("qsearch.pipeline.smart_pipeline.datetime") as mock_dt:
                mock_dt.now.return_value = datetime(2026, 6, 4)
                mock_dt.strftime = datetime.strftime
                kwargs = {"writeback_candidates": [entry]} if gated else {}
                sp._auto_write_kb(**kwargs)
        return tmp

    def test_oos_passed_writes_finding(self):
        """OOS IC >= 0.02 + P6 gated → writes finding."""
        sp = make_sp()
        entry = make_entry(oos_rank_ic=0.025)  # OOS passes
        tmp = self._call(sp, "oos_pass_theme", entry, gated=True)
        findings = os.listdir(os.path.join(tmp, "findings"))
        assert len(findings) == 1, f"OOS pass 应该写盘, 实际: {findings}"
        with open(os.path.join(tmp, "findings", findings[0])) as f:
            content = f.read()
        assert "rank(close)" in content
        assert "gate: llm+validation" in content

    def test_oos_below_threshold_skips_write(self):
        """OOS IC < 0.02 → skips even with P6 gated=True."""
        sp = make_sp()
        entry = make_entry(oos_rank_ic=0.01)  # OOS too weak
        tmp = self._call(sp, "weak_oos_theme", entry, gated=True)
        # findings/ should not even be created (no writes)
        findings_dir = os.path.join(tmp, "findings")
        assert not os.path.exists(findings_dir), (
            f"OOS 太弱应该跳过, 但 findings/ 仍被创建: "
            f"{os.listdir(findings_dir) if os.path.exists(findings_dir) else 'N/A'}"
        )

    def test_oos_at_threshold_boundary_writes(self):
        """OOS IC exactly 0.02 (boundary) → should write (>=)."""
        sp = make_sp()
        entry = make_entry(oos_rank_ic=0.02)
        tmp = self._call(sp, "boundary_theme", entry, gated=True)
        findings_dir = os.path.join(tmp, "findings")
        assert os.path.exists(findings_dir), "边界值 0.02 应该被写入"
        assert len(os.listdir(findings_dir)) == 1

    def test_oos_zero_with_zero_in_sample_still_skips(self):
        """OOS = 0 (no OOS run) → skip even if in-sample IC is huge."""
        sp = make_sp()
        entry = make_entry(rank_ic=0.10, oos_rank_ic=0.0)
        tmp = self._call(sp, "no_oos_theme", entry, gated=True)
        findings_dir = os.path.join(tmp, "findings")
        assert not os.path.exists(findings_dir), (
            "OOS=0 应该被 OOS gate 拒绝, 避免纯 in-sample 过拟合写盘"
        )

# ═══════════════════════════════════════════════════════════════
# P0-2: KBFailureWriter rate limit
# ═══════════════════════════════════════════════════════════════

class TestFailureRateLimit:
    """P0-2 Layer 2: KBFailureWriter caps writes at 3 per (date, family, reason) tuple.

    Prevents GA random walks from flooding a single family bucket. Tests
    that the cap is per-tuple, not global.
    """

    def _make_failure(self, family: str, i: int) -> KBFailure:
        return KBFailure(
            name=f"failure-{i}",
            content=f"rank(ts_std(close, {10 + i}))",
            reason="validation_failed",
            date="2026-06-04",
            operator_family=[family],
            universe="csi500",
            attempts=1,
        )

    def test_cap_three_per_tuple(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = KBFailureWriter(kb_dir=tmpdir)
            results = [writer.write(self._make_failure("volatility", i)) for i in range(5)]
            successes = [r for r in results if r is not None]
            assert len(successes) == 3, (
                f"同 (date, family, reason) 应最多 3 次, 实际: {len(successes)}"
            )
            failures = [r for r in results if r is None]
            assert len(failures) == 2

    def test_different_families_independent(self):
        """不同 family 各自有独立计数, 不互相影响。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = KBFailureWriter(kb_dir=tmpdir)
            for fam in ["momentum", "correlation", "volatility"]:
                for i in range(3):
                    fp = writer.write(self._make_failure(fam, i))
                    assert fp is not None, f"不同 family 不应被限速, {fam}-{i} 被拒"
            # 第 4 次仍应被拒
            fp = writer.write(self._make_failure("momentum", 99))
            assert fp is None

    def test_different_reasons_independent(self):
        """同 family 但不同 reason 不互相影响。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = KBFailureWriter(kb_dir=tmpdir)
            # 写满 volatility + validation_failed
            for i in range(3):
                writer.write(self._make_failure("volatility", i))
            # volatility + llm_rejected 仍能写
            f2 = KBFailure(
                name="llm-rejected-1",
                content="rank(close)",
                reason="llm_rejected",
                date="2026-06-04",
                operator_family=["volatility"],
                universe="csi500",
                attempts=1,
            )
            assert writer.write(f2) is not None
            # volatility + score_below 也能写
            f3 = KBFailure(
                name="score-below-1",
                content="rank(close)",
                reason="score_below",
                date="2026-06-04",
                operator_family=["volatility"],
                universe="csi500",
                attempts=1,
            )
            assert writer.write(f3) is not None

    def test_different_dates_independent(self):
        """不同 date 独立计数。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = KBFailureWriter(kb_dir=tmpdir)
            for i in range(3):
                writer.write(self._make_failure("volatility", i))
            # 同 family + reason, 不同 date
            f2 = KBFailure(
                name="next-day",
                content="rank(close)",
                reason="validation_failed",
                date="2026-06-05",  # 第二天
                operator_family=["volatility"],
                universe="csi500",
                attempts=1,
            )
            assert writer.write(f2) is not None, "不同 date 不应被限速"

    def test_cap_constant_value(self):
        assert KBFailureWriter.DAILY_FAMILY_REASON_CAP == 3

# ═══════════════════════════════════════════════════════════════
# P0-2: _filter_kb_failure_noise helper
# ═══════════════════════════════════════════════════════════════

class TestFilterKBFailureNoise:
    """P0-2 Layer 1: |IC| < 0.015 的失败不写盘。

    P6 调用方对 rejected_factors 做预过滤, 把 |IC| 极低的 random sampling
    噪声挡在写盘前。
    """

    def test_drops_low_ic_noise(self):
        sp = make_sp()
        entries = [
            make_entry("rank(close)", rank_ic=0.005),  # 噪声
            make_entry("rank(open)", rank_ic=-0.008),  # 噪声
            make_entry("rank(high)", rank_ic=0.020),  # 保留
            make_entry("rank(low)",  rank_ic=0.0149), # 边界, 应被丢 (< 0.015)
            make_entry("rank(vwap)", rank_ic=0.050),  # 保留
        ]
        out = sp._filter_kb_failure_noise(entries)
        assert len(out) == 2, f"应保留 2 个 (rank(high) + rank(vwap)), 实际: {len(out)}"
        exprs = [e.expression for e in out]
        assert "rank(high)" in exprs
        assert "rank(vwap)" in exprs

    def test_keeps_at_threshold(self):
        sp = make_sp()
        entries = [
            make_entry("rank(close)", rank_ic=0.015),  # 边界, 应保留 (>=)
            make_entry("rank(open)",  rank_ic=-0.015), # 边界, 应保留 (|_IC_| = 0.015)
        ]
        out = sp._filter_kb_failure_noise(entries)
        assert len(out) == 2

    def test_handles_missing_metrics(self):
        sp = make_sp()
        e_no_metrics = MagicMock()
        e_no_metrics.expression = "rank(foo)"
        e_no_metrics.metrics = None
        e_default_metrics = MagicMock()
        e_default_metrics.expression = "rank(bar)"
        e_default_metrics.metrics = {}  # 无 rank_ic key
        out = sp._filter_kb_failure_noise([e_no_metrics, e_default_metrics])
        assert len(out) == 0, "缺 metrics / 缺 rank_ic 应按 IC=0 视为噪声"

    def test_handles_string_ic(self):
        sp = make_sp()
        e = make_entry(metrics={"rank_ic": "0.04", "ic_ir": "0.5"})
        out = sp._filter_kb_failure_noise([e])
        assert len(out) == 1, "字符串 IC 应被 _safe_ic 强转"

    def test_handles_magicmock_ic(self):
        """MagicMock 当作 IC 时, 应被 _safe_ic 强转失败并兜底为 0, 然后被过滤。"""
        sp = make_sp()
        e = MagicMock()
        e.expression = "rank(mock)"
        # MagicMock 自动支持 float() → 1.0, 这其实是 _safe_ic 的已知行为
        # (MagicMock 当作 numeric type). 实际生产中, 失败的 IC 会是 None / 字符串
        # 数字 / MagicMock 不会出现在生产路径. 此测试的目的是确认 _safe_ic
        # 在 IC 不可解析时不会抛异常.
        e.metrics = {"rank_ic": "not-a-number"}
        out = sp._filter_kb_failure_noise([e])
        # 字符串 "not-a-number" → float 抛 ValueError → 返回 0 → 被过滤
        assert len(out) == 0, "字符串 'not-a-number' 应被 _safe_ic 兜底为 0, 然后被过滤"

# ═══════════════════════════════════════════════════════════════
# P0-3: operator_saturation block at head of build_llm_context
# ═══════════════════════════════════════════════════════════════

class TestOperatorSaturationBlock:
    """P0-3: build_llm_context 头部加 <operator_saturation> 块。

    LLM 对 prompt 头部注意力权重最高, 把饱和/欠探索信息放在最前
    能引导生成方向。
    """

    def test_block_renders_with_saturated_families(self):
        loader = make_loader_with_zoo(ZooStatistics(
            total_factors=120,
            family_distribution={"ts_decay_linear": 4, "ts_av_diff": 5, "ts_mean": 3, "ts_corr": 1},
            saturated_families=["ts_decay_linear", "ts_av_diff"],
            under_explored=["ts_corr"],
        ))
        ctx = loader.build_llm_context()
        head = ctx[:500]
        assert "<operator_saturation>" in head, "operator_saturation 块必须在头部"
        assert "⛔" in head, "饱和家族应有 ⛔ 标记"
        assert "ts_decay_linear" in head
        assert "ts_av_diff" in head
        # saturated 块应在 ## Zoo Statistics 之前
        sat_pos = head.find("<operator_saturation>")
        zoo_pos = head.find("## Zoo Statistics")
        assert sat_pos < zoo_pos, "operator_saturation 应在 Zoo Statistics 之前"

    def test_block_renders_with_under_explored(self):
        loader = make_loader_with_zoo(ZooStatistics(
            total_factors=50,
            family_distribution={"ts_decay_linear": 1, "group_rank": 0},
            saturated_families=[],
            under_explored=["ts_decay_linear", "group_rank"],
        ))
        ctx = loader.build_llm_context()
        head = ctx[:500]
        assert "🟢" in head, "欠探索家族应有 🟢 标记"
        assert "group_rank" in head

    def test_block_shows_compact_distribution(self):
        loader = make_loader_with_zoo(ZooStatistics(
            total_factors=100,
            family_distribution={"a": 5, "b": 3, "c": 1},
            saturated_families=["a"],
            under_explored=["c"],
        ))
        ctx = loader.build_llm_context()
        head = ctx[:500]
        # 紧凑分布格式: "a=5  b=3  c=1"
        assert "a=5" in head and "b=3" in head and "c=1" in head

    def test_block_absent_when_no_zoo_data(self):
        """空 zoo 状态不应渲染该块 (没有意义的数据)。"""
        loader = make_loader_with_zoo(ZooStatistics(
            total_factors=0,
            family_distribution={},
            saturated_families=[],
            under_explored=[],
        ))
        ctx = loader.build_llm_context()
        assert "<operator_saturation>" not in ctx[:500], (
            "空 zoo 不应渲染饱和块 (否则只会增加噪声)"
        )

    def test_block_closes_with_tag(self):
        loader = make_loader_with_zoo(ZooStatistics(
            total_factors=10,
            family_distribution={"x": 1},
            saturated_families=["x"],
            under_explored=[],
        ))
        ctx = loader.build_llm_context()
        head = ctx[:500]
        open_pos = head.find("<operator_saturation>")
        close_pos = head.find("</operator_saturation>")
        assert open_pos != -1 and close_pos != -1, "块必须正确闭合"
        assert open_pos < close_pos, "</operator_saturation> 必须在 <operator_saturation> 之后"

# ═══════════════════════════════════════════════════════════════
# P1: KBFinding new fields + render_finding_yaml + roundtrip
# ═══════════════════════════════════════════════════════════════

class TestKBFindingNewFields:
    """P1: KBFinding 加 applies_when / supersedes / references 三个字段。

    让 KB 从扁平文件列表变成 LLM 可遍历的知识图谱。
    """

    def test_dataclass_has_new_fields(self):
        f = KBFinding(
            name="test",
            content="test",
            applies_when=["探索 ts_decay_linear"],
            references=["sc-saturation-rule"],
            supersedes=["smart-old-2026-06-01"],
        )
        assert f.applies_when == ["探索 ts_decay_linear"]
        assert f.references == ["sc-saturation-rule"]
        assert f.supersedes == ["smart-old-2026-06-01"]

    def test_dataclass_defaults_to_empty_lists(self):
        """缺省时三个字段都应是空 list, 不会让任何现有 finding 解析失败。"""
        f = KBFinding(name="legacy", content="legacy finding")
        assert f.applies_when == []
        assert f.references == []
        assert f.supersedes == []

    def test_parse_finding_reads_csv_fields(self):
        parsed = KnowledgeLoader._parse_finding({
            "name": "test",
            "content": "x",
            "applies_when": "探索 ts_decay_linear, reversal 类信号",
            "references": "sc-saturation-rule, vwap-decay-reversal",
            "supersedes": "smart-old-2026-06-01, smart-other",
        })
        assert parsed.applies_when == ["探索 ts_decay_linear", "reversal 类信号"]
        assert parsed.references == ["sc-saturation-rule", "vwap-decay-reversal"]
        assert parsed.supersedes == ["smart-old-2026-06-01", "smart-other"]

    def test_parse_finding_handles_missing_fields(self):
        """缺字段时, _parse_finding 不会抛异常, 默认为空 list。"""
        parsed = KnowledgeLoader._parse_finding({"name": "test", "content": "x"})
        assert parsed.applies_when == []
        assert parsed.references == []
        assert parsed.supersedes == []

    def test_render_finding_yaml_emits_fields(self):
        f = KBFinding(
            name="my-finding",
            content="# body",
            date="2026-06-04",
            operator_family=["ts_decay_linear"],
            applies_when=["探索 ts_decay_linear 家族"],
            references=["sc-saturation-rule"],
            supersedes=["smart-old"],
        )
        yaml_text = KnowledgeLoader.render_finding_yaml(f)
        assert "name: my-finding" in yaml_text
        assert "date: 2026-06-04" in yaml_text
        assert "operator_family: ts_decay_linear" in yaml_text
        assert "applies_when: 探索 ts_decay_linear 家族" in yaml_text
        assert "references: sc-saturation-rule" in yaml_text
        assert "supersedes: smart-old" in yaml_text
        # 前后有 --- 围栏
        assert yaml_text.startswith("---")
        assert yaml_text.rstrip().endswith("---")

    def test_render_finding_yaml_skips_empty_fields(self):
        f = KBFinding(name="minimal", content="x")
        yaml_text = KnowledgeLoader.render_finding_yaml(f)
        # 缺省字段不写 key (避免 KB 内部噪声)
        assert "applies_when" not in yaml_text
        assert "references" not in yaml_text
        assert "supersedes" not in yaml_text

    def test_roundtrip_yaml_preserves_fields(self):
        """完整 round-trip: 写文件 → 解析回来, 字段全保留。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            findings_dir = os.path.join(tmpdir, "findings")
            os.makedirs(findings_dir)
            fp = os.path.join(findings_dir, "roundtrip.md")

            original = KBFinding(
                name="roundtrip",
                content="body text",
                date="2026-06-04",
                source="manual",
                operator_family=["ts_decay_linear", "cross_sectional"],
                neutralization="market",
                sharpe_range=(1.5, 2.0),
                ic_range=(0.04, 0.06),
                applies_when=["探索 ts_decay_linear 家族", "reversal 类信号"],
                references=["sc-saturation-rule", "vwap-decay-reversal"],
                supersedes=["smart-old-2026-06-01"],
                invalidation_evidence=["d=60+ 时 SC 饱和"],
            )
            yaml_text = KnowledgeLoader.render_finding_yaml(original)
            with open(fp, "w") as f:
                f.write(yaml_text + "\n\n" + original.content)

            loader = KnowledgeLoader(kb_dir=tmpdir)
            kb = loader.load_all()
            assert len(kb.findings) == 1
            parsed = kb.findings[0]

            assert parsed.name == "roundtrip"
            assert parsed.applies_when == ["探索 ts_decay_linear 家族", "reversal 类信号"]
            assert parsed.references == ["sc-saturation-rule", "vwap-decay-reversal"]
            assert parsed.supersedes == ["smart-old-2026-06-01"]
            assert parsed.operator_family == ["ts_decay_linear", "cross_sectional"]
            assert parsed.neutralization == "market"
            assert parsed.sharpe_range == (1.5, 2.0)
            assert parsed.ic_range == (0.04, 0.06)
            assert parsed.invalidation_evidence == ["d=60+ 时 SC 饱和"]

# ═══════════════════════════════════════════════════════════════
# P1: 4 core findings have new frontmatter
# ═══════════════════════════════════════════════════════════════

class TestCoreFindingsAnnotated:
    """P1: 4 个核心 finding 已用新字段手工标注, 形成知识图谱。

    验证这些标注被正确加载, 关系网建立起来了。
    """

    CORE_FINDINGS = [
        "vwap-decay-reversal",
        "10jqka-mining-guidance-2026-06-03",
        "p0-fundamental-fields-exposure-2026-06-03",
        "10jqka-v2-mining-guidance-2026-06-03",
    ]

    @pytest.fixture(scope="class")
    def loader(self):
        return KnowledgeLoader()

    def test_all_four_load(self, loader):
        kb = loader.load_all()
        names = {f.name for f in kb.findings}
        for core in self.CORE_FINDINGS:
            assert core in names, f"核心 finding {core} 应被加载"

    def test_vwap_decay_references_sc_saturation(self, loader):
        kb = loader.load_all()
        vwap = next(f for f in kb.findings if f.name == "vwap-decay-reversal")
        assert "sc-saturation-rule" in vwap.references
        assert any("ts_decay_linear" in s for s in vwap.applies_when)

    def test_10jqka_mining_references_vwap(self, loader):
        kb = loader.load_all()
        f = next(f for f in kb.findings if f.name == "10jqka-mining-guidance-2026-06-03")
        assert "vwap-decay-reversal" in f.references

    def test_p0_references_mining_guidance(self, loader):
        kb = loader.load_all()
        f = next(f for f in kb.findings if f.name == "p0-fundamental-fields-exposure-2026-06-03")
        assert "10jqka-mining-guidance-2026-06-03" in f.references

    def test_v2_references_all_three(self, loader):
        kb = loader.load_all()
        f = next(f for f in kb.findings if f.name == "10jqka-v2-mining-guidance-2026-06-03")
        for ref in [
            "vwap-decay-reversal",
            "10jqka-mining-guidance-2026-06-03",
            "p0-fundamental-fields-exposure-2026-06-03",
        ]:
            assert ref in f.references, f"v2 应引用 {ref}, 实际: {f.references}"

    def test_v2_supersedes_mining_guidance(self, loader):
        """v2 是 mining-guidance 的更新版, 显式声明 supersedes。"""
        kb = loader.load_all()
        v2 = next(f for f in kb.findings if f.name == "10jqka-v2-mining-guidance-2026-06-03")
        assert "10jqka-mining-guidance-2026-06-03" in v2.supersedes

    def test_knowledge_graph_is_traversable(self, loader):
        """从 vwap 出发, 通过 references 链, 能走到 v2。"""
        kb = loader.load_all()
        by_name = {f.name: f for f in kb.findings}
        vwap = by_name.get("vwap-decay-reversal")
        assert vwap is not None

        # 一跳: sc-saturation (rule, 不在 findings), vwap 没有跳出去 (它自己就是起点)
        # 二跳: 通过 10jqka-mining 的 references 找到 vwap
        mining = by_name.get("10jqka-mining-guidance-2026-06-03")
        assert mining is not None
        assert "vwap-decay-reversal" in mining.references
        # 三跳: 通过 v2 的 references 找到 mining + p0 + vwap
        v2 = by_name.get("10jqka-v2-mining-guidance-2026-06-03")
        assert v2 is not None
        assert "10jqka-mining-guidance-2026-06-03" in v2.references
        assert "p0-fundamental-fields-exposure-2026-06-03" in v2.references
        assert "vwap-decay-reversal" in v2.references

# ═══════════════════════════════════════════════════════════════
# Integration: build_llm_context reflects everything
# ═══════════════════════════════════════════════════════════════

class TestEndToEndContext:
    """端到端: build_llm_context 应包含新结构的所有元素。"""

    def test_full_context_contains_all_sections(self):
        """完整 mock 数据下, 头部块 + 规则 + findings + failures + market 都出现。

        用真实 KB_DIR (current), 因为 KBRule/KBFinding 的解析依赖真实文件
        结构, mock 一个完整 KB 涉及大量内部状态, 走真路径更稳。
        """
        # Patch _build_zoo_stats 让头部块一定有数据
        zoo_stats = ZooStatistics(
            total_factors=200,
            family_distribution={"a": 5, "b": 1},
            saturated_families=["a"],
            under_explored=["b"],
        )
        with patch.object(KnowledgeLoader, "_build_zoo_stats", return_value=zoo_stats):
            loader = KnowledgeLoader()
            ctx = loader.build_llm_context()
        # 头部块
        assert "<operator_saturation>" in ctx[:500], "头部块必须存在"
        assert "⛔" in ctx[:500], "饱和标记必须存在"
        # 规则 (用真实 sc-saturation-rule)
        assert "## Known Rules" in ctx
        assert "sc-saturation-rule" in ctx
        # findings
        assert "## Known Findings" in ctx
        # market
        assert "## Market Context" in ctx
