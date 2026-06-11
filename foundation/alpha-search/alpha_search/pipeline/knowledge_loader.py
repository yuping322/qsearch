"""Phase 0: Knowledge Loader — loads docs/knowledge/*.md + alpha_zoo stats + market regime.

Usage:
    from alpha_search.pipeline.knowledge_loader import KnowledgeLoader
    loader = KnowledgeLoader("alpha_zoo.db")
    kb = loader.load_all()
    print(loader.build_llm_context())
"""

import glob
import logging
import os
import re
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)

KB_DIR = os.environ.get("QUANTGPT_KB_DIR") or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docs", "knowledge")

FAMILY_TO_OPERATORS: dict[str, list[str]] = {
    "ts_shift": ["ts_shift"],
    "boll_mid": ["boll_mid"],                           # was ["sma"] — sma is alias of ts_mean, not boll_mid
    "smoothing": ["sma", "ema", "wma", "ts_av_diff"],
    "conditional": ["where", "trade_when", "clip"],
    "volatility": ["ts_std", "atr", "med", "skew", "kurt", "vari", "autocorr"],
    "power": ["power", "sign_power"],
    "arithmetic": ["add", "sub", "mul", "div"],
    "momentum": ["rsi", "macd", "ts_delta"],
    "technical": ["rsi", "macd", "atr", "boll_lower", "boll_mid", "boll_upper", "obv", "vpd"],
    "sign": ["sign", "sign_power"],
    "correlation": ["ts_corr", "ts_cov", "weighted_ts_corr"],
    "transform": ["zscore", "scale", "abs", "log", "sqrt", "tanh", "sigmoid", "exp", "negate", "normalize", "quantile"],
    "cross_sectional": ["rank", "zscore", "group_rank", "group_zscore", "pool_rank", "industry_zscore", "indneutralize", "ts_zscore"],
    "ts_decay_linear": ["decay_linear"],
    "ts_delta": ["ts_delta"],
    "ts_volatility": ["ts_std", "atr"],
    "ts_corr": ["ts_corr", "ts_cov"],
    "ts_rank": ["ts_rank"],
    "ts_mean": ["ts_mean", "ts_sum", "ts_min", "ts_max"],
    "ts_std": ["ts_std"],
    "ts_sum": ["ts_sum"],
    "ts_zscore": ["ts_zscore"],
    "product": ["product"],
    "ts_argmax": ["ts_argmax"],
    "ts_argmin": ["ts_argmin"],
    "max_min": ["max", "min"],
}


def _format_families(families: list[str]) -> str:
    """Format family labels with operator examples for LLM prompt."""
    parts = []
    for fam in sorted(families):
        ops = FAMILY_TO_OPERATORS.get(fam, [])
        if ops:
            parts.append(f"{fam} ({', '.join(ops[:3])})")
        else:
            parts.append(fam)
    return ", ".join(parts)


@dataclass
class KBRule:
    name: str = ""
    content: str = ""
    source: str = ""


@dataclass
class KBFinding:
    """A documented empirical signal — what works, in what regime, and
    where it stops working.

    The `invalidation_evidence` field lets the LLM see the
    failure-mode side of a finding without re-discovering it. The
    `operator_family` list lets `build_llm_context` cross-reference
    findings against the family that produced them.
    """
    name: str = ""
    content: str = ""
    ic_range: tuple = (0.0, 0.0)
    date: str = ""

    operator_family: list[str] = field(default_factory=list)
    neutralization: str | None = None
    sharpe_range: tuple[float, float] = (0.0, 0.0)
    valid_window: tuple[str, str] | None = None
    invalidation_evidence: list[str] = field(default_factory=list)
    source: str = ""

    # v3.9: knowledge-graph fields. Let findings reference each other
    # explicitly so LLM (and humans) can traverse relations instead of
    # reading a flat list.
    applies_when: list[str] = field(default_factory=list)
    supersedes: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)


@dataclass
class KBFailure:
    """A documented dead end in factor research.

    Schema extends the legacy 4-field form. New fields let the LLM
    skip exact directions that already failed under specific conditions
    instead of repeating them.
    """
    name: str = ""
    content: str = ""
    reason: str = ""
    date: str = ""

    operator_family: list[str] = field(default_factory=list)
    neutralization: str | None = None
    universe: str = "csi500"
    attempts: int = 1
    ic_observed: float | None = None
    failure_window: tuple[str, str] | None = None
    severity: str = "parametric"  # "structural" | "parametric"


_OPERATOR_TO_FAMILIES: dict[str, list[str]] = {}
for _fam, _ops in FAMILY_TO_OPERATORS.items():
    for _op in _ops:
        _OPERATOR_TO_FAMILIES.setdefault(_op, []).append(_fam)


def extract_operator_family(expression: str) -> list[str]:
    """Return all operator families referenced in `expression`.

    Example: 'rank(decay_linear(close, 10))' → ['cross_sectional', 'ts_decay_linear']

    BUG-AUDIT (2026-06-10, BUG-KB-SILENT-FAMILY): the previous
    implementation swallowed ALL exceptions via ``except Exception``
    and returned ``[]`` silently. When the parser regressed on a
    valid-looking expression (e.g. scientific-notation literal that
    the ``_NUMERIC_LITERAL_RE`` regex failed to strip), the entire
    factor silently lost its family assignment, the family-saturation
    counter skipped it, and the operator-family dedup missed it. Log
    the failure at DEBUG (so production logs are not spammed but
    ``-vv`` runs see it) and still return ``[]`` so the caller
    degrades gracefully — the change is purely observational.
    """
    if not expression:
        return []
    try:
        from alpha_engine.services.expression import extract_components

        comps = extract_components(expression)
        ops = list(comps.get("operators") or [])
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "[extract_operator_family] parse failed for %r: %s",
            expression[:80], exc,
        )
        return []
    families: list[str] = []
    seen: set[str] = set()
    for op in ops:
        for fam in _OPERATOR_TO_FAMILIES.get(op, []):
            if fam not in seen:
                families.append(fam)
                seen.add(fam)
    return families


@dataclass
class ZooStatistics:
    total_factors: int = 0
    family_distribution: dict[str, int] = field(default_factory=dict)
    saturated_families: list[str] = field(default_factory=list)
    under_explored: list[str] = field(default_factory=list)
    top_expressions: list[str] = field(default_factory=list)
    recent_best: list[str] = field(default_factory=list)


@dataclass
class MarketSnapshot:
    trend_direction: str = "unknown"
    volatility: str = "unknown"
    sector_rotation: str = ""


@dataclass
class StructuredKnowledge:
    rules: list[KBRule] = field(default_factory=list)
    findings: list[KBFinding] = field(default_factory=list)
    failures: list[KBFailure] = field(default_factory=list)
    zoo_stats: ZooStatistics = field(default_factory=ZooStatistics)
    market_regime: MarketSnapshot = field(default_factory=MarketSnapshot)


class KnowledgeLoader:
    def __init__(self, db_path: str = "alpha_zoo.db", zoo: Optional['AlphaZoo'] = None, kb_dir: str | None = None):
        self.db_path = db_path
        self.kb_dir = kb_dir or KB_DIR
        self._zoo = zoo
        # H6 2-level cache:
        # L1: file_path → (mtime, parsed_entry_dict)
        # L2: full StructuredKnowledge keyed by (kb_dir, zoo_signature,
        #     failure_max_age_days, prune_signature)
        self._file_cache: dict[str, tuple[float, dict]] = {}
        self._structured_cache: dict[tuple, StructuredKnowledge] = {}

    def invalidate_cache(self) -> None:
        """Drop both L1 and L2 caches. Call after writes to the KB."""
        self._file_cache.clear()
        self._structured_cache.clear()

    def refresh_zoo_stats(self, zoo: 'AlphaZoo') -> None:
        """M3: Update internal zoo reference and invalidate caches post-bootstrap.

        Call this instead of creating a new KnowledgeLoader when the zoo
        has been seeded (e.g. after cold-start bootstrap GA) so the existing
        loader reuses its file caches for rules/findings/failures.
        """
        self._zoo = zoo
        self._structured_cache.clear()

    @staticmethod
    def _parse_date_safe(date_val) -> datetime | None:
        """Safely parse a date value, returning None on failure."""
        if date_val is None:
            return None
        if isinstance(date_val, datetime):
            return date_val
        if hasattr(date_val, 'strftime'):
            from datetime import date as _date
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

    def load_all(
        self,
        failure_max_age_days: int | None = 30,
        recursive_kb: bool = True,
    ) -> StructuredKnowledge:
        # H6 L2 cache: only valid when zoo signature hasn't changed and
        # the caller wants the same TTL.
        zoo_sig = self._zoo_signature()
        cache_key = (self.kb_dir, zoo_sig, failure_max_age_days, recursive_kb)
        cached = self._structured_cache.get(cache_key)
        if cached is not None:
            return cached

        rules = self._load_markdown_files(
            os.path.join(self.kb_dir, "rules"), recursive=recursive_kb,
        )
        findings = self._load_markdown_files(
            os.path.join(self.kb_dir, "findings"), recursive=recursive_kb,
        )
        failures = self._load_markdown_files(
            os.path.join(self.kb_dir, "failures"), recursive=recursive_kb,
        )

        parsed_rules = [KBRule(name=r.get("name", ""), content=r.get("content", ""), source=r.get("source", "")) for r in rules]
        parsed_findings = [self._parse_finding(f) for f in findings]
        parsed_failures = [self._parse_failure(fl) for fl in failures]

        # v3.1+: Auto-prune stale failure files at startup. Default 30-day TTL
        # prevents the KB from growing unbounded (observed: 500+ forbidden_matches_failure
        # entries after a few weeks of pipeline runs, all from same theme name).
        if failure_max_age_days is not None and failure_max_age_days > 0:
            try:
                self.prune_old_failures(max_age_days=failure_max_age_days, dry_run=False)
            except Exception as e:
                logger.warning(f"KB auto-prune failed (continuing without): {e}")
            cutoff_date = (datetime.now() - timedelta(days=failure_max_age_days)).date()
            before = len(parsed_failures)
            parsed_failures = [
                f for f in parsed_failures
                if not f.date or (self._parse_date_safe(f.date) or datetime.min).date() >= cutoff_date
            ]
            dropped = before - len(parsed_failures)
            if dropped:
                logger.info(
                    f"KB age-prune: dropped {dropped}/{before} failures older than "
                    f"{failure_max_age_days} days (cutoff={cutoff_date})"
                )

        zoo_stats = self._build_zoo_stats()
        market_regime = self._detect_market_regime(zoo_stats=zoo_stats)

        result = StructuredKnowledge(
            rules=parsed_rules,
            findings=parsed_findings,
            failures=parsed_failures,
            zoo_stats=zoo_stats,
            market_regime=market_regime,
        )
        # H6: L2 cache — keyed on (kb_dir, zoo_sig, ttl). The caller must
        # call invalidate_cache() after writing to the KB.
        self._structured_cache[cache_key] = result
        return result

    def _zoo_signature(self) -> tuple:
        """A cheap signature of zoo state. Invalidated when entries change."""
        zoo = self._zoo
        if zoo is None:
            return ("__no_zoo__", 0, 0)
        try:
            n = len(zoo)
            # Use top entry's id+metric as a cheap "has-it-changed" probe
            top_id = ""
            top_ic = 0.0
            for e in list(zoo._entries.values())[:5]:
                if e.id and e.metrics.get("rank_ic", 0) > top_ic:
                    top_id = e.id
                    top_ic = e.metrics.get("rank_ic", 0)
            return (id(zoo), n, top_id, round(top_ic, 6))
        except Exception:
            return ("__err__", 0, 0)

    @staticmethod
    def _parse_failure(meta: dict) -> KBFailure:
        """Build a KBFailure from frontmatter, auto-filling operator_family from expression."""
        op_fam_raw = meta.get("operator_family", "")
        if op_fam_raw:
            operator_family = [s.strip() for s in op_fam_raw.split(",") if s.strip()]
        else:
            operator_family = []

        if not operator_family and meta.get("expression"):
            operator_family = extract_operator_family(meta["expression"])

        neutralization = meta.get("neutralization") or None
        if neutralization in ("", "none", "None"):
            neutralization = None

        ic_raw = meta.get("ic_observed", "")
        ic_observed: float | None
        try:
            ic_observed = float(ic_raw) if ic_raw not in ("", None) else None
        except (ValueError, TypeError):
            ic_observed = None

        attempts_raw = meta.get("attempts", "1")
        try:
            attempts = int(attempts_raw)
        except (ValueError, TypeError):
            attempts = 1

        window_raw = meta.get("failure_window", "")
        failure_window: tuple[str, str] | None = None
        if window_raw and ".." in window_raw:
            parts = window_raw.split("..", 1)
            if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                failure_window = (parts[0].strip(), parts[1].strip())

        severity = meta.get("severity", "parametric")
        if severity not in ("structural", "parametric"):
            severity = "parametric"

        return KBFailure(
            name=meta.get("name", ""),
            content=meta.get("content", ""),
            reason=meta.get("reason", ""),
            date=meta.get("date", ""),
            operator_family=operator_family,
            neutralization=neutralization,
            universe=meta.get("universe", "csi500") or "csi500",
            attempts=attempts,
            ic_observed=ic_observed,
            failure_window=failure_window,
            severity=severity,
        )

    @staticmethod
    def _parse_finding(meta: dict) -> KBFinding:
        """Build a KBFinding from frontmatter.

        Tolerant of legacy files that have no frontmatter (returns empty
        defaults rather than (0.0, 0.0) for ic_range). New frontmatter
        fields are all optional; missing ones default sensibly.
        """
        op_fam_raw = meta.get("operator_family", "")
        operator_family = (
            [s.strip() for s in op_fam_raw.split(",") if s.strip()]
            if op_fam_raw
            else []
        )

        neutralization = meta.get("neutralization") or None
        if neutralization in ("", "none", "None"):
            neutralization = None

        def _tuple(key: str, lo: float, hi: float) -> tuple[float, float]:
            try:
                lo_v = float(meta.get(f"{key}_min", lo))
            except (ValueError, TypeError):
                lo_v = lo
            try:
                hi_v = float(meta.get(f"{key}_max", hi))
            except (ValueError, TypeError):
                hi_v = hi
            return (lo_v, hi_v)

        valid_window: tuple[str, str] | None = None
        win_raw = meta.get("valid_window", "")
        if win_raw and ".." in win_raw:
            parts = win_raw.split("..", 1)
            if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                valid_window = (parts[0].strip(), parts[1].strip())

        invalidation_evidence_raw = meta.get("invalidation_evidence", "")
        if invalidation_evidence_raw:
            invalidation_evidence = [
                s.strip() for s in invalidation_evidence_raw.split(";") if s.strip()
            ]
        else:
            invalidation_evidence = []

        def _csv_list(key: str) -> list[str]:
            raw = meta.get(key, "")
            return [s.strip() for s in raw.split(",") if s.strip()] if raw else []

        return KBFinding(
            name=meta.get("name", ""),
            content=meta.get("content", ""),
            ic_range=_tuple("ic", 0.0, 0.0),
            date=meta.get("date", ""),
            operator_family=operator_family,
            neutralization=neutralization,
            sharpe_range=_tuple("sharpe", 0.0, 0.0),
            valid_window=valid_window,
            invalidation_evidence=invalidation_evidence,
            source=meta.get("source", ""),
            applies_when=_csv_list("applies_when"),
            supersedes=_csv_list("supersedes"),
            references=_csv_list("references"),
        )

    @staticmethod
    def render_finding_yaml(f: KBFinding) -> str:
        """Render a KBFinding's frontmatter as YAML for manual or programmatic creation.

        Inverse of ``_parse_finding``. Empty list fields are skipped to
        keep the on-disk frontmatter compact.
        """
        lines = ["---"]
        if f.name:
            lines.append(f"name: {f.name}")
        if f.date:
            lines.append(f"date: {f.date}")
        if f.source:
            lines.append(f"source: {f.source}")
        if f.operator_family:
            lines.append(f"operator_family: {', '.join(f.operator_family)}")
        if f.neutralization:
            lines.append(f"neutralization: {f.neutralization}")
        if f.ic_range and f.ic_range != (0.0, 0.0):
            lines.append(f"ic_min: {f.ic_range[0]}")
            lines.append(f"ic_max: {f.ic_range[1]}")
        if f.sharpe_range and f.sharpe_range != (0.0, 0.0):
            lines.append(f"sharpe_min: {f.sharpe_range[0]}")
            lines.append(f"sharpe_max: {f.sharpe_range[1]}")
        if f.valid_window:
            lines.append(f"valid_window: {'..'.join(f.valid_window)}")
        if f.invalidation_evidence:
            lines.append(
                f"invalidation_evidence: {'; '.join(f.invalidation_evidence)}"
            )
        if f.applies_when:
            lines.append(f"applies_when: {', '.join(f.applies_when)}")
        if f.references:
            lines.append(f"references: {', '.join(f.references)}")
        if f.supersedes:
            lines.append(f"supersedes: {', '.join(f.supersedes)}")
        lines.append("---")
        return "\n".join(lines)

    def prune_old_failures(self, max_age_days: int = 30, dry_run: bool = False):
        """Prune stale failure files older than max_age_days. No-op if SeedManager unavailable."""
        try:
            from alpha_search.pipeline.knowledge_loader import SeedManager
            seed_mgr = SeedManager(self.kb_dir)
            seed_mgr.prune_old_failures(max_age_days, dry_run)
        except Exception as e:
            logger.debug(f"prune_old_failures skipped: {e}")

    def _load_markdown_files(
        self,
        dir_path: str,
        recursive: bool = False,
        skip_subdirs: tuple[str, ...] = (".quarantine",),
    ) -> list[dict]:
        if not os.path.isdir(dir_path):
            return []
        entries = []
        if recursive:
            pattern = os.path.join(dir_path, "**", "*.md")
            candidates = glob.glob(pattern, recursive=True)
        else:
            pattern = os.path.join(dir_path, "*.md")
            candidates = glob.glob(pattern)
        for fp in sorted(candidates):
            try:
                # Skip quarantined / explicitly excluded subdirectories. The
                # relative path check is path-portable (works on Windows too).
                rel = os.path.relpath(fp, dir_path)
                parts = rel.split(os.sep)
                if any(p in skip_subdirs for p in parts[:-1]):
                    continue
                mtime = os.path.getmtime(fp)
                cached = self._file_cache.get(fp)
                if cached and cached[0] == mtime:
                    entries.append(cached[1])
                    continue
                with open(fp, "r") as f:
                    content = f.read()
                name = os.path.splitext(os.path.basename(fp))[0]
                meta = self._parse_frontmatter(content)
                meta["name"] = name
                meta["content"] = self._strip_frontmatter(content)
                self._file_cache[fp] = (mtime, meta)
                entries.append(meta)
            except Exception as e:
                logger.warning(f"Failed to load KB file {fp}: {e}")
        return entries

    def _parse_frontmatter(self, content: str) -> dict:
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
    def _strip_frontmatter(content: str) -> str:
        """Extract body content after frontmatter (strip YAML block)."""
        lines = content.split("\n")
        if lines and lines[0].strip() == "---":
            for i, line in enumerate(lines[1:], 1):
                if line.strip() == "---":
                    body = "\n".join(lines[i + 1:]).strip()
                    return body if body else content
        return content.strip()

    def _build_zoo_stats(self) -> ZooStatistics:
        stats = ZooStatistics()
        try:
            if self._zoo is not None:
                zoo = self._zoo
            else:
                from alpha_engine.engine.zoo import AlphaZoo
                logger.warning("[KnowledgeLoader] 未传入 zoo 实例, 创建只读副本")
                zoo = AlphaZoo(self.db_path, readonly=True)
            stats.total_factors = len(zoo)
            families = {}
            for entry in zoo:
                fam = entry.operator_family or "unknown"
                families[fam] = families.get(fam, 0) + 1
            stats.family_distribution = families
            stats.saturated_families = [k for k, v in families.items() if v >= 5]
            stats.under_explored = [k for k, v in families.items() if v <= 1]
            stats.top_expressions = zoo.get_top_expressions(k=10, min_rank_ic=0.0)
            recent = []
            cutoff = datetime.now() - timedelta(days=7)
            for entry in zoo:
                if hasattr(entry, "created_at") and entry.created_at is not None:
                    ca = entry.created_at
                    if isinstance(ca, str):
                        try:
                            ca = datetime.fromisoformat(ca)
                        except ValueError:
                            continue
                    if ca >= cutoff:
                        recent.append(entry.expression)
            stats.recent_best = recent[:5]
            if self._zoo is None:
                zoo.close()
        except Exception as e:
            logger.warning(f"Failed to build zoo stats: {e}")
        return stats

    def _detect_market_regime(self, zoo_stats: ZooStatistics | None = None) -> MarketSnapshot:
        snap = MarketSnapshot()
        try:
            from alpha_engine.core.regime import detect_regime
            rc = detect_regime()
            # Map RegimeCondition -> MarketSnapshot (backward compat)
            trend_map = {
                "strong_bull": "strong", "bull": "strong", "weak_bull": "weak",
                "mixed": "mixed",
                "weak_bear": "weak", "bear": "weak", "strong_bear": "strong",
    "ts_zscore": ["ts_zscore"],
    "product": ["product"],
    "ts_argmax": ["ts_argmax"],
    "ts_argmin": ["ts_argmin"],
    "max_min": ["max", "min"],
            }
            snap.trend_direction = trend_map.get(rc.trend, "unknown")
            snap.volatility = rc.volatility if rc.volatility != "moderate" else "moderate"
            # sector_rotation: use dispersion as proxy for cross-sector divergence
            if rc.dispersion == "high":
                snap.sector_rotation = "high"
            elif rc.dispersion == "low":
                snap.sector_rotation = "low"
            else:
                snap.sector_rotation = ""
        except Exception:
            pass
        return snap

    def check_cold_start(self) -> bool:
        stats = self._build_zoo_stats()
        return stats.total_factors < 50

    def get_failures_for_family(self, family: str, top_n: int = 5) -> list[KBFailure]:
        """Return recent failures whose operator_family contains `family`.

        Used by build_llm_context(focus_family=...) to give the LLM
        a tight, relevant summary of dead ends in a specific direction.
        """
        kb = self.load_all()
        matches = [f for f in kb.failures if family in (f.operator_family or [])]
        matches.sort(key=lambda f: f.date, reverse=True)
        return matches[:top_n]

    def get_blacklisted_families(self, min_attempts: int = 5) -> list[tuple[str, str]]:
        """Return (family, universe) pairs with `min_attempts`+ failures.

        Future integration with W3: this lets the LLM skip exhausted directions
        without hard-coding blacklists.
        """
        kb = self.load_all()
        counter: dict[tuple[str, str], int] = {}
        for f in kb.failures:
            for fam in f.operator_family or []:
                key = (fam, f.universe)
                counter[key] = counter.get(key, 0) + f.attempts
        return [k for k, v in counter.items() if v >= min_attempts]

    def build_llm_context(
        self,
        focus_family: str | None = None,
        max_tokens: int = 4000,
    ) -> str:
        """Build a markdown block for LLM prompt injection.

        If `focus_family` is set, the failures section is restricted to entries
        whose operator_family contains it, and a one-line family summary
        replaces the global Known Failures list.

        Args:
            focus_family: optional operator family to bias failures retrieval.
            max_tokens: soft upper bound on the rendered context size.
                Token count is approximated as ``len(text) // 4`` (English
                text; LLM tokens average ~4 chars). Sections added after
                the budget is exhausted are silently dropped, and a single
                warning is logged so operators notice when the KB outgrows
                the LLM context.
        """
        kb = self.load_all()
        lines = []
        # Approximate token count: 1 token ≈ 4 chars (English). LLM prompts
        # routinely run 2-3x this for Chinese / mixed content, so 4000 tokens
        # here is conservative — actual prompt will be slightly larger.
        approx_tokens = 0
        max_chars = max_tokens * 4

        def _append(text: str, section: str) -> bool:
            """Append a line; return False if budget exceeded."""
            nonlocal approx_tokens
            new_total = approx_tokens + (len(text) + 1) // 4
            if new_total > max_chars and approx_tokens > 0:
                logger.warning(
                    f"[KB] LLM context budget exhausted at '{section}' "
                    f"(~{approx_tokens}/{max_tokens} tokens, dropping remainder)"
                )
                return False
            lines.append(text)
            approx_tokens = new_total
            return True

        # v3.9: HEAD — operator_saturation block first. LLM attention
        # weight is highest at the prompt head, so saturated / under-explored
        # family signals go here, not buried in Zoo Statistics.
        families = kb.zoo_stats.family_distribution
        saturated = kb.zoo_stats.saturated_families
        under = kb.zoo_stats.under_explored
        if families:
            _append("<operator_saturation>", "Operator Saturation")
            if saturated:
                _append(
                    f"⛔ SATURATED (avoid repeating): "
                    f"{', '.join(f'{f}({families.get(f, 0)}/5)' for f in sorted(saturated))}",
                    "Operator Saturation",
                )
            if under:
                _append(
                    f"🟢 UNDER-EXPLORED (consider these): "
                    f"{', '.join(f'{f}({families.get(f, 0)})' for f in sorted(under))}",
                    "Operator Saturation",
                )
            all_fams = sorted(families.items(), key=lambda x: -x[1])
            _append(
                "  ".join(f"{f}={c}" for f, c in all_fams[:15]),
                "Operator Saturation",
            )
            _append("</operator_saturation>", "Operator Saturation")
            _append("", "Operator Saturation")

        _append("## Zoo Statistics", "Zoo Statistics")
        _append(f"Total factors: {kb.zoo_stats.total_factors}", "Zoo Statistics")
        _append(
            f"Family distribution: {kb.zoo_stats.family_distribution}",
            "Zoo Statistics",
        )
        if kb.zoo_stats.saturated_families:
            if not _append(
                f"Saturated families: {', '.join(kb.zoo_stats.saturated_families)}",
                "Zoo Statistics",
            ):
                return "\n".join(lines)
        if kb.zoo_stats.under_explored:
            if not _append(
                f"Under-explored: {_format_families(kb.zoo_stats.under_explored)}",
                "Zoo Statistics",
            ):
                return "\n".join(lines)
        if kb.zoo_stats.top_expressions:
            _append("Top expressions:", "Zoo Statistics")
            for e in kb.zoo_stats.top_expressions[:5]:
                if not _append(f"  - {e}", "Top expressions"):
                    return "\n".join(lines)
        _append("", "Zoo Statistics")
        if kb.rules:
            _append("## Known Rules", "Rules")
            for r in kb.rules:
                if not _append(f"- {r.name}: {r.content[:200]}", "Rules"):
                    return "\n".join(lines)
            _append("", "Rules")
        if kb.findings:
            _append("## Known Findings", "Findings")
            for f in kb.findings:
                if not _append(f"- {f.name}: {f.content[:200]}", "Findings"):
                    return "\n".join(lines)
            _append("", "Findings")

        if focus_family:
            focused = self.get_failures_for_family(focus_family, top_n=5)
            if focused:
                _append(
                    f"## Dead Ends in '{focus_family}' (read before mutating this family)",
                    "Failures",
                )
                for f in focused:
                    if not _append(
                        self._format_failure_one_liner(f), "Failures",
                    ):
                        return "\n".join(lines)
                blacklisted = self.get_blacklisted_families()
                if any(fam == focus_family for fam, _ in blacklisted):
                    _append(
                        f"⚠️  '{focus_family}' has hit blacklist threshold (>=5 attempts) — pivot recommended.",
                        "Failures",
                    )
                _append("", "Failures")
        elif kb.failures:
            _append("## Known Failures", "Failures")
            for f in kb.failures:
                failure_text = f.reason or f.content[:200]
                if not _append(f"- {f.name}: {failure_text}", "Failures"):
                    return "\n".join(lines)
            _append("", "Failures")

        _append("## Market Context", "Market Context")
        _append(
            f"Trend: {kb.market_regime.trend_direction} | "
            f"Volatility: {kb.market_regime.volatility} | "
            f"{kb.market_regime.sector_rotation}",
            "Market Context",
        )
        # Cheap one-liner so operators can see the budget utilisation in logs.
        logger.debug(
            f"[KB] build_llm_context ≈ {approx_tokens}/{max_tokens} tokens "
            f"({100 * approx_tokens / max_tokens:.0f}% of budget)"
        )
        return "\n".join(lines)

    @staticmethod
    def _format_failure_one_liner(f: KBFailure) -> str:
        """Compact LLM-friendly line: '- family=X, attempts=N, ic=0.01, universe=Y: <reason>'."""
        parts = [f"- {f.name}"]
        if f.operator_family:
            parts.append(f"family={','.join(f.operator_family)}")
        if f.universe:
            parts.append(f"universe={f.universe}")
        if f.neutralization:
            parts.append(f"neut={f.neutralization}")
        parts.append(f"attempts={f.attempts}")
        if f.ic_observed is not None:
            parts.append(f"ic={f.ic_observed:+.4f}")
        if f.failure_window:
            parts.append(f"window={'..'.join(f.failure_window)}")
        if f.severity == "structural":
            parts.append("[STRUCTURAL]")
        summary = "; ".join(parts[1:])
        reason = f.reason or f.content[:120]
        return f"{parts[0]}: {summary} — {reason}"


class KBFailureWriter:
    """Persist KBFailure entries to docs/knowledge/failures/ as markdown.

    Enforces the new schema: missing required fields raise ValidationError.
    The auto-generated filename is `<date>_<family>_<reason>.md` to keep
    failures sortable and family-grouped in `ls`.
    """

    FAILURES_DIR_NAME = "failures"
    REQUIRED_FIELDS = ("expression", "date", "reason", "operator_family", "universe")
    VALID_REASONS = (
        "validation_failed", "llm_rejected", "score_below", "dedup",
        "anti_overfit_failed", "rolling_failed", "single_signal",
        "dead_branch", "structural_collapse", "no_operators",
    )
    # v3.9: cap writes per (date, family, reason) tuple. Prevents GA
    # random walks from flooding a single family bucket.
    DAILY_FAMILY_REASON_CAP = 3

    def __init__(self, kb_dir: str = KB_DIR):
        self.failures_dir = os.path.join(kb_dir, self.FAILURES_DIR_NAME)
        os.makedirs(self.failures_dir, exist_ok=True)
        self._name_index: dict[str, int] = {}

    def write(self, failure: KBFailure, allow_append: bool = True) -> str | None:
        """Write a single KBFailure to disk. Returns the filepath, or None if rate-limited.

        If a file with the same date+family+reason already exists and
        `allow_append=True` (default), the new failure is appended as a
        second body block in the same file. This keeps the failures
        directory compact while preserving per-entry detail.

        v3.9: enforces DAILY_FAMILY_REASON_CAP per (date, family, reason).
        Once the cap is hit, additional writes are silently dropped
        (returns None) to prevent noise from random-walk variants
        accumulating.

        Raises ValueError if any required field is missing or invalid.
        """
        self._validate(failure)
        # v3.9: rate-limit by (date, family, reason). Different families,
        # reasons, or dates each have their own counter so legitimate
        # variations aren't penalized.
        family_key = failure.operator_family[0] if failure.operator_family else "_none_"
        rate_key = (failure.date, family_key, failure.reason)
        existing = self._name_index.get(rate_key, 0)
        if existing >= self.DAILY_FAMILY_REASON_CAP:
            logger.info(
                f"KBFailureWriter: rate-limited {rate_key} "
                f"({existing}/{self.DAILY_FAMILY_REASON_CAP} writes today)"
            )
            return None
        base_fp = self._filepath(failure)
        if os.path.exists(base_fp) and allow_append:
            self._append_block(base_fp, failure)
            self._name_index[rate_key] = existing + 1
            logger.info(f"KBFailureWriter: appended to {base_fp}")
            return base_fp
        if os.path.exists(base_fp) and not allow_append:
            self._name_index.setdefault(rate_key, max(existing, 1))
            logger.info(f"KBFailureWriter: skipping existing {base_fp}")
            return base_fp

        frontmatter = self._render_frontmatter(failure)
        body = self._render_body(failure, is_append=False)
        with open(base_fp, "w", encoding="utf-8") as f:
            f.write(frontmatter + "\n" + body)
        self._name_index[rate_key] = existing + 1
        logger.info(f"KBFailureWriter: wrote {base_fp}")
        return base_fp

    @staticmethod
    def _render_body(failure: KBFailure, is_append: bool) -> str:
        if not is_append:
            heading = f"# {failure.name or 'Failure'}"
        else:
            heading = f"## {failure.name or 'Failure'}"
        return (
            f"{heading}\n\n"
            f"{failure.content or failure.reason}\n\n"
            f"## Evidence\n"
            f"- Reason: `{failure.reason}`\n"
            f"- Operator family: `{', '.join(failure.operator_family)}`\n"
            f"- Universe: `{failure.universe}`\n"
            + (
                f"- Neutralization: `{failure.neutralization}`\n"
                if failure.neutralization
                else ""
            )
            + f"- Attempts: {failure.attempts}\n"
            + (
                f"- IC observed: `{failure.ic_observed:+.4f}`\n"
                if failure.ic_observed is not None
                else ""
            )
            + (
                f"- Failure window: `{'..'.join(failure.failure_window)}`\n"
                if failure.failure_window
                else ""
            )
            + f"- Severity: `{failure.severity}`\n"
        )

    def _append_block(self, fp: str, failure: KBFailure) -> None:
        block = "\n" + self._render_body(failure, is_append=True)
        with open(fp, "a") as f:
            f.write(block)

    def write_batch(self, failures: list[KBFailure]) -> tuple[list[str], int]:
        """Write multiple KBFailures; returns (paths, new_files_count)."""
        seen: set[str] = set()
        paths: list[str] = []
        new_files = 0
        for fl in failures:
            try:
                fp = self.write(fl)
                paths.append(fp)
                if fp not in seen:
                    seen.add(fp)
                    new_files += 1
            except ValueError as e:
                logger.warning(f"KBFailureWriter: skipped {fl.name}: {e}")
        return paths, new_files

    @staticmethod
    def _validate(f: KBFailure) -> None:
        if not f.date:
            raise ValueError("date is required")
        if not f.reason:
            raise ValueError("reason is required")
        if f.reason not in KBFailureWriter.VALID_REASONS:
            raise ValueError(f"reason '{f.reason}' not in {KBFailureWriter.VALID_REASONS}")
        if not f.operator_family:
            raise ValueError("operator_family is required (extract via extract_operator_family)")
        if not f.universe:
            raise ValueError("universe is required")
        if f.attempts < 1:
            raise ValueError("attempts must be >= 1")
        if f.severity not in ("structural", "parametric"):
            raise ValueError("severity must be 'structural' or 'parametric'")

    def _filepath(self, f: KBFailure) -> str:
        """BUG-16: 之前 safe_fam 截断到 40 字符, 导致 "cross_sectional" 变成
        "cross_se", 多 family 时信息丢失, 多个不同失败被合到同一文件名.

        修复: 不再截断 (Linux 文件名支持 255 字符), 但加上一个 short hash
        保证文件名唯一 (避免 (date, family, reason) 重复的 entry 共用同一文件).
        """
        import hashlib
        safe_fam = "_".join(sorted(f.operator_family)) or "unknown"
        safe_reason = f.reason.replace("/", "-")
        # 8-char hash of (date+fam+reason+universe) ensures uniqueness
        # when the same triple would otherwise collide on different days
        h_input = f"{f.date}|{safe_fam}|{safe_reason}|{f.universe}"
        h = hashlib.sha1(h_input.encode()).hexdigest()[:8]
        # date_fam_reason_hash, length well under 255 even with long family lists
        name = f"{f.date}_{safe_fam}_{safe_reason}_{h}"
        return os.path.join(self.failures_dir, f"{name}.md")

    @staticmethod
    def _render_frontmatter(f: KBFailure) -> str:
        lines = [
            "---",
            f"date: {f.date}",
            f"reason: {f.reason}",
            f"universe: {f.universe}",
            f"operator_family: {', '.join(f.operator_family)}",
            f"attempts: {f.attempts}",
            f"severity: {f.severity}",
        ]
        if f.neutralization:
            lines.append(f"neutralization: {f.neutralization}")
        if f.ic_observed is not None:
            lines.append(f"ic_observed: {f.ic_observed:+.6f}")
        if f.failure_window:
            lines.append(f"failure_window: {'..'.join(f.failure_window)}")
        if f.content and len(f.content) > 200:
            lines.append("expression: <see content>")
        lines.append("---")
        return "\n".join(lines)


SEEDS_DIR = os.path.join(KB_DIR, "seeds")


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

        Mirrors KnowledgeLoader._parse_date_safe so SeedManager is
        self-contained (no dependency on a loader instance).
        """
        if date_val is None:
            return None
        if isinstance(date_val, datetime):
            return date_val
        from datetime import date as _date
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

        Called by KnowledgeLoader.prune_old_failures. Returns the list of
        file paths that were (or would be, in dry_run) removed.

        Conservative heuristics:
          - severity=structural files are NEVER removed (they encode
            dead-ends, not regime-dependent failures)
          - files with multiple appended failure blocks (more than one
            top-level `## ` heading in the body) are skipped — the
            file's frontmatter date reflects the FIRST block, so we'd
            lose newer appended entries by deleting the whole file
          - malformed dates (unparseable) are kept
        """
        failures_dir = os.path.join(os.path.dirname(self.seed_dir), "failures")
        if not os.path.isdir(failures_dir):
            return []
        # Compare at day granularity so a file dated exactly N days ago
        # is treated as "exactly N days old" (kept when threshold == N),
        # not "N days minus a few microseconds" (which would be deleted).
        cutoff_date = (datetime.now() - timedelta(days=max_age_days)).date()
        removed: list[str] = []
        for fp in glob.glob(os.path.join(failures_dir, "**/*.md"), recursive=True):
            try:
                with open(fp, "r") as f:
                    content = f.read()
                meta = self._parse_frontmatter(content)
                if meta.get("severity", "parametric") == "structural":
                    continue
                date_str = meta.get("date", "")
                if not date_str:
                    continue
                parsed = self._parse_date_safe(date_str)
                if parsed is None:
                    continue
                if parsed.date() >= cutoff_date:
                    continue
                # Skip files with appended multi-block content to avoid
                # losing newer entries that share the same file.
                body = content
                if body.startswith("---"):
                    end = body.find("\n---", 4)
                    if end != -1:
                        body = body[end + 4:]
                if body.count("\n## ") > 0:
                    continue
                removed.append(fp)
            except Exception as e:
                logger.warning(f"prune_old_failures: skipping {fp}: {e}")
        if not dry_run:
            for fp in removed:
                try:
                    os.remove(fp)
                except OSError as e:
                    logger.warning(f"prune_old_failures: failed to remove {fp}: {e}")
        logger.info(
            f"prune_old_failures: {len(removed)} files {'would be ' if dry_run else ''}"
            f"removed (cutoff={cutoff_date}, max_age_days={max_age_days}, dry_run={dry_run})"
        )
        return removed
