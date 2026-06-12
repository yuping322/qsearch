"""Factor Master — 统一因子元数据管理。

核心职责：
  1. 对所有因子做风格分类（value / momentum / quality / lowvol / size / growth / tech / crossasset）
  2. 生命周期管理（active / deprecated / research / new）
  3. 跨 (pool, horizon) 的评估快照聚合
  4. 缺口分析（哪些算子/字段还没用上）
  5. 输出统一的 `factors_master.yaml`

用法:
    from qsearch.strategy._master import FactorCatalog

    catalog = FactorCatalog()
    catalog.discover()                    # 从 YAML + 注册表发现所有因子
    catalog.classify_all()                # 自动分类
    catalog.gap_analysis()                # 算子/字段覆盖检查
    catalog.export_master("factors_master.yaml")  # 输出大全 YAML
"""

from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


# ── 风格标签 ────────────────────────────────────────────────────────────────

class FactorStyle(str, Enum):
    """因子风格大类 (8 类)。"""
    VALUE = "value"           # 估值类: PB/PE/PS low
    MOMENTUM = "momentum"     # 动量类: 趋势、反转
    QUALITY = "quality"       # 质量类: ROE/ROA/盈利质量
    LOWVOL = "lowvol"         # 低波动: 风险/波动率
    SIZE = "size"             # 规模类: 市值
    GROWTH = "growth"         # 成长类: YoY 增长率
    TECH = "tech"             # 技术类: 量价/换手率/资金流
    CROSSASSET = "crossasset" # 跨市场: 宏观/另类
    UNCERTAIN = "uncertain"   # 无法自动归类


class LifecycleStatus(str, Enum):
    """因子生命周期状态。"""
    ACTIVE = "active"         # 可用 (Sharpe >= 0.3 且 IC 稳定)
    DEPRECATED = "deprecated" # 已失效 (|Sharpe| < 0.1)
    HARMFUL = "harmful"       # 有害 (Sharpe < -0.3)
    RESEARCH = "research"     # 研究阶段 (未充分评估)
    PENDING = "pending"       # 待评估 (尚未跑过分池评估)


# ── 因子元数据 ──────────────────────────────────────────────────────────────

@dataclass
class EvalSnapshot:
    """一条因子在某 (pool, horizon) 下的评估快照。"""
    pool: str
    horizon: int
    grade: str
    rank_ic: float = 0.0
    sharpe: float = 0.0
    turnover: float = 1.0
    annual_return: float = 0.0
    max_drawdown: float = 0.0
    ic_half_life: float = 0.0
    ic_stability: float = 0.0
    metric_path: str = "mock"
    evaluated_at: str = ""

    @classmethod
    def from_registry_entry(cls, entry) -> EvalSnapshot:
        return cls(
            pool=entry.pool, horizon=entry.horizon, grade=entry.grade,
            rank_ic=entry.rank_ic, sharpe=entry.sharpe, turnover=entry.turnover,
            metric_path=entry.metric_path, evaluated_at=entry.last_run,
            ic_half_life=entry.ic_half_life, ic_stability=entry.ic_stability,
        )


@dataclass
class FactorDef:
    """一个因子的完整元数据定义。"""
    name: str
    expr: str
    group: str = ""
    source: str = ""
    style: FactorStyle = FactorStyle.UNCERTAIN
    status: LifecycleStatus = LifecycleStatus.PENDING
    tags: list[str] = field(default_factory=list)
    description: str = ""
    operators: list[str] = field(default_factory=list)
    fields: list[str] = field(default_factory=list)
    family: str = ""
    evals: list[EvalSnapshot] = field(default_factory=list)
    best_sharpe: float = 0.0
    best_ic: float = 0.0
    recent_grade: str = ""

    @property
    def cross_pool_stability(self) -> float:
        sharpes = [e.sharpe for e in self.evals if e.metric_path == "full"]
        if len(sharpes) < 2:
            return 0.0
        import statistics
        std = statistics.stdev(sharpes)
        if std < 0.01:
            return 10.0
        return min(10.0, 1.0 / std / len(sharpes) * 10)

    def to_dict(self) -> dict:
        d = {
            "name": self.name, "expr": self.expr, "group": self.group,
            "source": self.source, "style": self.style.value,
            "status": self.status.value, "tags": self.tags,
            "description": self.description, "operators": self.operators,
            "fields": self.fields, "family": self.family,
            "best_sharpe": round(self.best_sharpe, 4),
            "best_ic": round(self.best_ic, 6),
            "recent_grade": self.recent_grade,
            "cross_pool_stability": round(self.cross_pool_stability, 4),
        }
        if self.evals:
            d["evals"] = [asdict(e) for e in self.evals]
        return d


# ── 目录管理器 ──────────────────────────────────────────────────────────────

class FactorCatalog:
    """统一因子目录 — 所有因子的单一真相来源。"""

    STYLE_KEYWORDS: dict[FactorStyle, set[str]] = {
        FactorStyle.VALUE:       {"pb", "pe", "ps", "value", "book_to", "yield"},
        FactorStyle.MOMENTUM:    {"momentum", "reversal", "trend", "ts_delta", "gap",
                                   "long_reversal", "short_reversal", "mom_"},
        FactorStyle.QUALITY:     {"roe", "roa", "quality", "profit", "margin",
                                   "ocf", "eps", "earnings", "fscore"},
        FactorStyle.LOWVOL:      {"vol", "volatility", "std", "low_vol", "beta",
                                   "risk", "atr", "dispersion"},
        FactorStyle.SIZE:        {"cap", "size", "market_cap", "small", "shares"},
        FactorStyle.GROWTH:      {"growth", "yoy", "increase", "delta_eps", "revenue"},
        FactorStyle.TECH:        {"volume", "turnover", "amount", "corr", "vwap",
                                   "close", "open", "high", "low", "limit", "money_flow",
                                   "north_flow", "margin_balance", "big_order",
                                   "macd", "rsi", "obv", "vpd", "boll", "ema"},
        FactorStyle.CROSSASSET:  {"cross", "macro", "synthetic", "lending_rate", "sentiment"},
    }

    def __init__(self, registry_path: str = "output/factor_registry.json",
                 repo_root: str = "."):
        self.repo_root = Path(repo_root).resolve()
        self.registry_path = self.repo_root / registry_path if not os.path.isabs(registry_path) else Path(registry_path)
        self.factors: dict[str, FactorDef] = {}
        self.by_style: dict[str, list[str]] = {s.value: [] for s in FactorStyle}
        self.by_status: dict[str, list[str]] = {s.value: [] for s in LifecycleStatus}
        self.by_group: dict[str, list[str]] = defaultdict(list)

    # ── 发现 ──

    def discover(self, yaml_paths: list[str] | None = None) -> FactorCatalog:
        if yaml_paths is None:
            yaml_paths = [
                str(self.repo_root / "strategies" / "factors.yaml"),
                str(self.repo_root / "strategies" / "research_factors.yaml"),
            ]
        for path in yaml_paths:
            self._load_yaml(path)
        self._merge_registry()
        self._extract_ops_fields()
        return self

    def _load_yaml(self, path: str) -> None:
        if not os.path.exists(path):
            logger.warning(f"YAML not found: {path}")
            return
        with open(path) as f:
            data = yaml.safe_load(f)
        source = Path(path).stem
        for g in data.get("groups", []):
            gname = g.get("name", "unknown")
            for factor in g.get("factors", []):
                name = factor["name"]
                if name not in self.factors:
                    self.factors[name] = FactorDef(
                        name=name, expr=factor["expr"],
                        group=gname, source=source,
                    )
                if "description" in factor and not self.factors[name].description:
                    self.factors[name].description = factor["description"]

    def _merge_registry(self) -> None:
        if not self.registry_path.exists():
            return
        try:
            with open(self.registry_path) as f:
                data: dict = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return

        from qsearch.strategy._registry import RegistryEntry
        for k, entries in data.items():
            for e_data in entries:
                try:
                    entry = RegistryEntry(**e_data)
                except Exception:
                    continue
                name = entry.name
                if name in self.factors:
                    fd = self.factors[name]
                else:
                    fd = FactorDef(name=name, expr=entry.expr,
                                   group=entry.group, source="registry")
                    self.factors[name] = fd
                fd.evals.append(EvalSnapshot.from_registry_entry(entry))

        for fd in self.factors.values():
            full = [e for e in fd.evals if e.metric_path == "full"]
            if full:
                fd.best_sharpe = max(e.sharpe for e in full)
                fd.best_ic = max(abs(e.rank_ic) for e in full)
                fd.recent_grade = max(full, key=lambda e: e.evaluated_at).grade
                self._infer_status(fd)
            else:
                fd.status = LifecycleStatus.PENDING

    def _infer_status(self, fd: FactorDef) -> None:
        full = [e for e in fd.evals if e.metric_path == "full"]
        if not full:
            fd.status = LifecycleStatus.PENDING
            return
        avg_sharpe = sum(e.sharpe for e in full) / len(full)
        if avg_sharpe >= 0.3:
            fd.status = LifecycleStatus.ACTIVE
        elif avg_sharpe <= -0.3:
            fd.status = LifecycleStatus.HARMFUL
        elif abs(avg_sharpe) < 0.1:
            fd.status = LifecycleStatus.DEPRECATED
        else:
            fd.status = LifecycleStatus.RESEARCH

    def _extract_ops_fields(self) -> None:
        try:
            from qsearch.engine._expression_tools import ExpressionTools
            for fd in self.factors.values():
                try:
                    fd.operators = ExpressionTools.extract_operators(fd.expr)
                    fd.fields = ExpressionTools.extract_fields(fd.expr)
                    fd.family = ExpressionTools.detect_operator_family(fd.expr)
                except Exception:
                    pass
        except ImportError:
            pass

    # ── 分类 ──

    def classify_all(self) -> FactorCatalog:
        for fd in self.factors.values():
            fd.style = self._classify(fd)
            self.by_style[fd.style.value].append(fd.name)
            self.by_status[fd.status.value].append(fd.name)
            self.by_group[fd.group].append(fd.name)
        return self

    def _classify(self, fd: FactorDef) -> FactorStyle:
        expr_lower = fd.expr.lower()
        all_tokens = set(fd.fields + fd.operators) | {fd.family}
        tokens_lower = {t.lower() for t in all_tokens}

        scores: dict[FactorStyle, int] = {}
        for style, keywords in self.STYLE_KEYWORDS.items():
            score = 0
            for kw in keywords:
                if kw in expr_lower or kw in tokens_lower:
                    score += 1
                if kw in fd.name.lower():
                    score += 2
            scores[style] = score

        if "indneutralize" in fd.operators:
            if "pb" in fd.fields or "pe" in fd.fields or "ps" in fd.fields:
                scores[FactorStyle.VALUE] += 3
            if "roe" in fd.fields or "roa" in fd.fields:
                scores[FactorStyle.QUALITY] += 3

        best = max(scores, key=scores.get)
        if scores[best] == 0:
            return FactorStyle.TECH
        return best

    # ── 缺口分析 ──

    def gap_analysis(self) -> dict[str, Any]:
        result: dict[str, Any] = {}

        try:
            from alpha_engine.core.operators import OperatorRegistry, ALL_OPS
            all_ops = sorted(ALL_OPS)
            used_ops = set()
            for fd in self.factors.values():
                used_ops.update(fd.operators)
            unused_ops = sorted(set(all_ops) - used_ops)
            result["operators"] = {
                "total": len(all_ops), "used": len(used_ops),
                "unused_count": len(unused_ops), "unused": unused_ops,
                "coverage_pct": round(len(used_ops) / max(len(all_ops), 1) * 100, 1),
            }
        except ImportError:
            result["operators"] = {"error": "cannot import OperatorRegistry"}

        try:
            from alpha_engine.core.field_registry import ALL_FIELDS, PRICE_FIELDS, MONEY_FLOW_FIELDS, FUNDAMENTAL_FIELDS, LIMIT_FIELDS
            all_fields = set(ALL_FIELDS)
            used_fields = set()
            for fd in self.factors.values():
                used_fields.update(fd.fields)

            result["fields"] = {
                "total": len(all_fields), "used": len(used_fields),
                "unused_count": len(all_fields - used_fields),
                "unused": sorted(all_fields - used_fields),
                "coverage_pct": round(len(used_fields) / max(len(all_fields), 1) * 100, 1),
            }
            for cat_name, cat_set in [("price", PRICE_FIELDS), ("moneyflow", MONEY_FLOW_FIELDS),
                                       ("fundamental", FUNDAMENTAL_FIELDS), ("limit", LIMIT_FIELDS)]:
                used_in_cat = used_fields & cat_set
                unused_in_cat = cat_set - used_fields
                result.setdefault("fields_by_category", {})[cat_name] = {
                    "total": len(cat_set), "used": len(used_in_cat),
                    "unused": sorted(unused_in_cat),
                }
        except ImportError:
            result["fields"] = {"error": "cannot import field_registry"}

        return result

    def new_direction_analysis(self, gap: dict | None = None) -> list[dict]:
        if gap is None:
            gap = self.gap_analysis()

        suggestions = []

        if "operators" in gap and "unused" in gap["operators"]:
            unused = gap["operators"]["unused"]
            for op in unused:
                suggestions.append({
                    "type": "new_operator", "operator": op,
                    "priority": "high" if op in ("macd", "rsi", "atr", "decay_linear", "autocorr") else "medium",
                    "reason": f"算子 {op} 尚未在任何因子中使用",
                    "example_template": self._operator_template(op),
                })

        if "fields" in gap and "unused" in gap["fields"]:
            unused_fields = gap["fields"]["unused"]
            for field in unused_fields:
                priority = "high" if field in ("high", "low", "dividend_yield", "roic",
                                                "current_ratio", "revenue_yoy") else "medium"
                suggestions.append({
                    "type": "new_field", "field": field, "priority": priority,
                    "reason": f"字段 {field} 尚未在任何因子中使用",
                    "example_template": f"rank({field})",
                })

        style_counts = {s: len(v) for s, v in self.by_style.items()}
        for style, count in style_counts.items():
            if count < 10 and style != "uncertain":
                suggestions.append({
                    "type": "style_gap", "style": style, "priority": "high" if count < 5 else "medium",
                    "reason": f"风格 '{style}' 仅 {count} 个因子，覆盖率不足",
                })

        priority_order = {"high": 0, "medium": 1, "low": 2}
        suggestions.sort(key=lambda s: (priority_order.get(s["priority"], 9), s["type"]))
        return suggestions

    def _operator_template(self, op: str) -> str:
        templates = {
            "macd": "rank(macd(close, 12, 26, 9))",
            "rsi": "rank(-1 * rsi(close, 14) - 50)",
            "atr": "rank(-1 * atr(close, 14))",
            "obv": "rank(obv(close, volume))",
            "vpd": "rank(vpd(close, volume, 20))",
            "boll_upper": "rank(close / boll_upper(close, 20, 2) - 1)",
            "boll_lower": "rank(boll_lower(close, 20, 2) / close - 1)",
            "boll_mid": "rank(close / boll_mid(close, 20) - 1)",
            "autocorr": "rank(-1 * autocorr(returns, 10))",
            "skew": "rank(-1 * skew(close, 20))",
            "kurt": "rank(-1 * kurt(close, 20))",
            "group_rank": "rank(group_rank(close, industry))",
            "group_zscore": "rank(group_zscore(close, industry))",
            "product": "rank(product(1 + returns, 10) - 1)",
        }
        return templates.get(op, f"rank({op}(close, 20))")

    # ── 导出 ──

    def statistics(self) -> dict[str, Any]:
        total = len(self.factors)
        style_stats = {}
        for style in FactorStyle:
            names = self.by_style.get(style.value, [])
            if names:
                style_stats[style.value] = len(names)
        status_stats = {}
        for status in LifecycleStatus:
            names = self.by_status.get(status.value, [])
            if names:
                status_stats[status.value] = len(names)
        active = len(self.by_status.get("active", []))
        deprecated = len(self.by_status.get("deprecated", []))
        group_stats = {g: len(fs) for g, fs in self.by_group.items()}

        return {
            "total_factors": total, "by_style": style_stats, "by_status": status_stats,
            "by_group": group_stats,
            "active_pct": round(active / max(total, 1) * 100, 1),
            "deprecated_pct": round(deprecated / max(total, 1) * 100, 1),
            "evaluated": total - len(self.by_status.get("pending", [])),
            "pending": len(self.by_status.get("pending", [])),
        }

    def get_active_factors(self, min_sharpe: float = 0.3) -> list[FactorDef]:
        active = [fd for fd in self.factors.values()
                  if fd.best_sharpe >= min_sharpe and fd.status == LifecycleStatus.ACTIVE]
        active.sort(key=lambda fd: -fd.best_sharpe)
        return active

    def export_master(self, output_path: str, include_all: bool = True) -> str:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        export_groups = []

        for style in FactorStyle:
            if style == FactorStyle.UNCERTAIN:
                continue
            names = self.by_style.get(style.value, [])
            if not names:
                continue
            style_factors = []
            for n in names:
                fd = self.factors[n]
                if not include_all and fd.status not in (LifecycleStatus.ACTIVE, LifecycleStatus.RESEARCH):
                    continue
                entry = {"name": fd.name, "expr": fd.expr, "status": fd.status.value, "tags": fd.tags}
                if fd.best_sharpe != 0 or fd.best_ic != 0:
                    entry["best_sharpe"] = round(fd.best_sharpe, 4)
                    entry["best_ic"] = round(fd.best_ic, 6)
                    entry["recent_grade"] = fd.recent_grade
                style_factors.append(entry)
            if style_factors:
                export_groups.append({
                    "name": f"style_{style.value}", "style": style.value,
                    "description": self._style_description(style),
                    "count": len(style_factors), "factors": style_factors,
                })

        uncertain = self.by_style.get("uncertain", [])
        if uncertain:
            export_groups.append({
                "name": "style_uncertain", "style": "uncertain",
                "description": "未自动归类的因子", "count": len(uncertain),
                "factors": [{"name": n, "expr": self.factors[n].expr,
                             "status": self.factors[n].status.value} for n in uncertain],
            })

        total = sum(len(g["factors"]) for g in export_groups)
        payload = {"generated_at": datetime.now().isoformat(), "total_factors": total, "groups": export_groups}

        with open(output_path, "w") as f:
            yaml.dump(payload, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

        logger.info(f"Master YAML exported: {output_path} ({total} factors)")
        return output_path

    def _style_description(self, style: FactorStyle) -> str:
        descs = {
            FactorStyle.VALUE: "估值类因子 — 基于 PB/PE/PS 等估值指标的低估策略",
            FactorStyle.MOMENTUM: "动量类因子 — 价格趋势跟踪与反转策略",
            FactorStyle.QUALITY: "质量类因子 — 基于 ROE/ROA/盈利质量的优质公司筛选",
            FactorStyle.LOWVOL: "低波动类因子 — 低风险/低波动率策略",
            FactorStyle.SIZE: "规模类因子 — 市值效应与小盘溢价",
            FactorStyle.GROWTH: "成长类因子 — 营收/盈利增长驱动的策略",
            FactorStyle.TECH: "技术类因子 — 量价/换手率/资金流/技术指标",
            FactorStyle.CROSSASSET: "跨市场类因子 — 宏观与另类数据驱动的策略",
            FactorStyle.UNCERTAIN: "未自动归类因子",
        }
        return descs.get(style, "")

    def print_report(self) -> None:
        stats = self.statistics()
        sep = "=" * 70
        print(f"\n{sep}")
        print(f"  Factor Master · 因子大全总览")
        print(f"{sep}")
        print(f"  总因子数: {stats['total_factors']}")
        print(f"  已评估:   {stats['evaluated']}  待评估: {stats['pending']}")
        print(f"\n  ▸ 状态分布:")
        for status, count in sorted(stats['by_status'].items()):
            print(f"    {status:<12}: {count:>4}  ({count/stats['total_factors']*100:.1f}%)")
        print(f"\n  ▸ 风格分布:")
        for style, count in sorted(stats['by_style'].items()):
            bar = "█" * max(1, count // 5)
            print(f"    {style:<15}: {count:>4}  {bar}")
        print(f"\n  ▸ 活跃因子 Top 10:")
        active = self.get_active_factors()
        for i, fd in enumerate(active[:10], 1):
            print(f"    {i:>2}. {fd.name:<28} sharpe={fd.best_sharpe:+.3f}  ic={fd.best_ic:+.5f}  [{fd.recent_grade}]")
        print(f"\n  ▸ Group 分布:")
        for g, count in sorted(stats['by_group'].items(), key=lambda x: -x[1]):
            print(f"    {g:<25}: {count:>3}")
        print(sep)
