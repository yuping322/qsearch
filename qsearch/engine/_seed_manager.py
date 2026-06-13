"""SeedManager — seeds auto-discovery with aging + OOS-decay-based pruning.

Moved from pipeline/knowledge_loader.py per ADR-0003 to resolve the
engine→pipeline circular dependency.

SeedManager is a search-related persistence class that manages seed
expressions across sessions. It belongs in engine/ because:
  - engine/ is the natural home for search-related persistence
  - pipeline/ already depends on engine/, so pipeline→engine is correct
  - The class has zero pipeline-internal dependencies
"""

from __future__ import annotations

import glob
import logging
import os
import re
from datetime import datetime, timedelta, date as _date

logger = logging.getLogger(__name__)

# KB_DIR and SEEDS_DIR replicate the definitions from pipeline/knowledge_loader.py
# so SeedManager is self-contained (no dependency on the pipeline module).
_KB_DIR = os.environ.get(
    "QUANTGPT_KB_DIR"
) or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "docs",
    "knowledge",
)
SEEDS_DIR = os.path.join(_KB_DIR, "seeds")


class SeedManager:
    """Seeds auto-discovery with aging + OOS-decay-based pruning + capacity cap.

    Seeds are stored as markdown files in docs/knowledge/seeds/ with frontmatter:
      expression, date, ic, ic_ir, pool, source, theme, oos_composite, tier

    Aging: load_seeds() sorts by date desc, returns top-N most recent.
    v3.3 容量管理:
      - max_seeds (default 200): 磁盘上保留的种子最大数量
      - OOS 衰减淘汰: 当 OOS IR < 阈值 (default 0.05) 时, 视为已失效, 优先淘汰
      - 保留策略: 按 (OOS composite desc, date desc) 排序, 留前 max_seeds
      - 旧行为: 永不删除 (本方法覆盖默认)
    """

    DEFAULT_MAX_SEEDS = 200
    OOS_PRUNE_THRESHOLD = 0.05  # OOS IR < 此值视为失效

    def __init__(self, seed_dir: str = SEEDS_DIR, max_seeds: int | None = None):
        self.seed_dir = seed_dir
        self.max_seeds = max_seeds if max_seeds is not None else self.DEFAULT_MAX_SEEDS
        os.makedirs(self.seed_dir, exist_ok=True)

    def load_seeds(self, top_n: int = 20) -> list[dict]:
        """Load N most recent seeds, ordered by date descending."""
        if not os.path.isdir(self.seed_dir):
            return []
        entries = []
        for fp in sorted(glob.glob(os.path.join(self.seed_dir, "**/*.md"), recursive=True)):
            try:
                with open(fp) as f:
                    content = f.read()
                meta = self._parse_frontmatter(content)
                if "expression" not in meta:
                    continue
                meta["content"] = content
                meta["_filepath"] = fp
                entries.append(meta)
            except Exception as e:
                logger.warning(f"Failed to load seed {fp}: {e}")
        entries.sort(key=lambda e: e.get("date", "2000-01-01"), reverse=True)
        selected = entries[:top_n]
        logger.info(f"SeedManager: loaded {len(selected)}/{len(entries)} seeds (top_n={top_n})")
        return selected

    def load_seed_expressions(self, top_n: int = 20) -> list[str]:
        """Convenience wrapper: returns only expression strings."""
        seeds = self.load_seeds(top_n=top_n)
        return [s["expression"] for s in seeds]

    def prune_seeds(self, oos_data: dict | None = None) -> int:
        """v3.3: 按 OOS 衰减 + 容量上限淘汰种子.

        Args:
            oos_data: dict 映射 expression -> {"oos_ir": float, "oos_composite": float, ...}
                     若为 None, 仅做容量上限淘汰 (按 date 保留最新)

        Returns: 删除的种子文件数.

        淘汰优先级 (从高到低):
          1. OOS IR < OOS_PRUNE_THRESHOLD 且 已有 OOS 数据
          2. 日期最旧
        """
        if not os.path.isdir(self.seed_dir):
            return 0
        all_files = sorted(glob.glob(os.path.join(self.seed_dir, "**/*.md"), recursive=True))
        if len(all_files) <= self.max_seeds and (oos_data is None or not oos_data):
            return 0

        # 加载所有种子的元信息
        entries: list[dict] = []
        for fp in all_files:
            try:
                with open(fp) as f:
                    content = f.read()
                meta = self._parse_frontmatter(content)
                meta["_filepath"] = fp
                entries.append(meta)
            except Exception as e:
                logger.warning(f"Prune: failed to parse {fp}: {e}")

        # 标记: OOS 失效的优先淘汰
        def _priority(e: dict) -> tuple:
            expr = e.get("expression", "")
            oos_info = (oos_data or {}).get(expr, {}) if oos_data else {}
            oos_ir = oos_info.get("oos_ir", 0.0)
            oos_dead = 1 if (oos_info and oos_ir < self.OOS_PRUNE_THRESHOLD) else 0
            # 优先淘汰: (oos_dead desc, date asc) → 越旧越先淘汰
            return (oos_dead, e.get("date", "2000-01-01"))

        entries.sort(key=_priority)
        # 保留前 max_seeds
        to_keep = set(e["_filepath"] for e in entries[:self.max_seeds])
        removed = 0
        for e in entries[self.max_seeds:]:
            try:
                os.remove(e["_filepath"])
                removed += 1
                logger.info(
                    f"Pruned seed: {os.path.basename(e['_filepath'])} "
                    f"(date={e.get('date', '?')}, ic={e.get('ic', 0):.4f})"
                )
            except OSError as e:
                logger.warning(f"Failed to remove {e['_filepath']}: {e}")
        if removed:
            logger.info(
                f"SeedManager.prune_seeds: {len(all_files) - removed} → {len(all_files) - removed + removed} "
                f"(removed {removed}, max={self.max_seeds}, oos_dead_threshold={self.OOS_PRUNE_THRESHOLD})"
            )
        return removed

    def write_seed(self, expression: str, ic: float, ic_ir: float,
                   pool: str, theme: str, source: str = "smart_pipeline",
                   horizon: int = 5) -> str | None:
        if not expression or not isinstance(expression, str) or not expression.strip():
            logger.warning("Seed rejected: empty/invalid expression")
            return None
        expression = expression.strip()
        if len(expression) < 3:
            logger.warning(f"Seed rejected: expression too short ({len(expression)} chars)")
            return None
        if ic is None or ic_ir is None:
            logger.warning("Seed rejected: ic or ic_ir is None")
            return None
        try:
            ic = float(ic)
            ic_ir = float(ic_ir)
        except (ValueError, TypeError):
            logger.warning("Seed rejected: ic or ic_ir not numeric")
            return None
        if ic == 0.0:
            logger.warning("Seed rejected: IC is zero")
            return None

        exists = self._find_duplicate(expression)
        if exists:
            existing_ic = float(exists.get("ic", 0) or 0)
            if abs(ic) <= abs(existing_ic):
                logger.info(f"Seed dup (ic not better): {expression[:50]}")
                return None
            logger.info(f"Seed dup but ic improved: {existing_ic:.4f} → {ic:.4f}")

        name = self._expr_to_filename(expression)
        fp = os.path.join(self.seed_dir, f"{name}.md")
        if os.path.exists(fp) and not exists:
            return None

        today = datetime.now().strftime("%Y-%m-%d")
        md = (
            f"---\n"
            f"expression: {expression}\n"
            f"date: {today}\n"
            f"ic: {ic:.6f}\n"
            f"ic_ir: {ic_ir:.4f}\n"
            f"pool: {pool}\n"
            f"source: {source}\n"
            f"theme: {theme}\n"
            f"horizon: {horizon}\n"
            f"---\n"
            f"# {expression}\n\n"
            f"Discovered via {source}, theme \"{theme}\", on {pool} pool.\n"
            f"IC={ic:.4f}, IC_IR={ic_ir:.4f}, horizon={horizon}d.\n"
        )
        with open(fp, "w", encoding="utf-8") as f:
            f.write(md)
        logger.info(f"Seed written: {fp}")
        return fp

    def _find_duplicate(self, expression: str) -> dict | None:
        norm = self._normalize(expression)
        if not os.path.isdir(self.seed_dir):
            return None
        for fp in sorted(glob.glob(os.path.join(self.seed_dir, "**/*.md"), recursive=True)):
            try:
                with open(fp) as f:
                    content = f.read()
                meta = self._parse_frontmatter(content)
                stored_expr = meta.get("expression", "")
                if self._normalize(stored_expr) == norm:
                    meta["_filepath"] = fp
                    return meta
            except Exception:
                continue
        return None

    @staticmethod
    def _normalize(expr: str) -> str:
        return "".join(expr.split())

    @staticmethod
    def _expr_to_filename(expr: str) -> str:
        safe = re.sub(r'[^a-zA-Z0-9_]', '_', expr)
        safe = re.sub(r'_+', '_', safe).strip("_")[:120]
        if not safe:
            safe = "seed"
        return safe

    @staticmethod
    def _parse_frontmatter(content: str) -> dict:
        meta = {}
        lines = content.split("\n")
        if lines and lines[0].strip() == "---":
            for line in lines[1:]:
                if line.strip() == "---":
                    break
                if ":" in line:
                    k, _, v = line.partition(":")
                    meta[k.strip()] = v.strip()
        return meta

    @staticmethod
    def _parse_date_safe(date_val) -> datetime | None:
        """Parse YYYY-MM-DD (or ISO datetime) → datetime, None on failure.

        Self-contained (no dependency on KnowledgeLoader).
        """
        if date_val is None:
            return None
        if isinstance(date_val, datetime):
            return date_val
        if isinstance(date_val, _date):
            return datetime(date_val.year, date_val.month, date_val.day)
        try:
            return datetime.strptime(str(date_val)[:10], "%Y-%m-%d")
        except (ValueError, TypeError):
            pass
        try:
            d = int(str(date_val))
            if d > 19000101:
                return datetime(d // 10000, (d // 100) % 100, d % 100)
        except (ValueError, TypeError):
            pass
        return None

    def prune_old_failures(self, max_age_days: int = 30, dry_run: bool = True) -> list[str]:
        """Delete failure markdown files older than `max_age_days`.

        Returns the list of file paths that were (or would be, in dry_run) removed.

        Conservative heuristics:
          - severity=structural files are NEVER removed (they encode
            dead-ends, not regime-dependent failures)
          - files with multiple appended failure blocks (more than one
            top-level ``## `` heading in the body) are skipped — the
            file's frontmatter date reflects the FIRST block, so we'd
            lose newer appended entries by deleting the whole file
          - malformed dates (unparseable) are kept
        """
        failures_dir = os.path.join(os.path.dirname(self.seed_dir), "failures")
        if not os.path.isdir(failures_dir):
            return []
        cutoff_date = (datetime.now() - timedelta(days=max_age_days)).date()
        removed: list[str] = []
        for fp in glob.glob(os.path.join(failures_dir, "**/*.md"), recursive=True):
            try:
                with open(fp, "r") as f:
                    content = f.read()
                meta = self._parse_frontmatter(content)
                if meta.get("severity", "parametric") == "structural":
                    continue
                body = content.split("---", 2)[-1].strip() if "---" in content else content
                heading_count = body.count("\n## ")
                if heading_count > 1:
                    continue
                file_date = self._parse_date_safe(meta.get("date"))
                if file_date is None:
                    continue
                if file_date.date() < cutoff_date:
                    if dry_run:
                        removed.append(fp)
                    else:
                        os.remove(fp)
                        removed.append(fp)
            except Exception:
                continue
        return removed


__all__ = ["SeedManager", "SEEDS_DIR"]
