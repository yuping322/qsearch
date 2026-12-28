"""
SearchState — 检查点/恢复管理器

记录持续搜索的状态，支持中断恢复。
F_zoo 由 SQLite 自行持久化，本模块只记搜索元状态。
"""

import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from qsearch.infra.resource_lock import try_resource_lock

if TYPE_CHECKING:
    from qsearch.engine._formula_mcts import FormulaMCTS
    from qsearch.engine.zoo import AlphaZoo

logger = logging.getLogger(__name__)


class SearchState:
    """一份可序列化的搜索状态快照"""

    def __init__(self):
        self.iterations: int = 0
        self.searches_completed: int = 0
        self.completed_seeds: list[str] = []
        self.completed_pools: list[str] = []
        self.completed_holding_periods: list[int] = []
        self.best_score: float = -float("inf")
        self.best_formula: str = ""
        self.zoo_count: int = 0
        self.timestamp: str = ""
        self.elapsed_hours: float = 0.0
        self.current_seed: str = ""
        self.current_pool: str = ""
        self.current_holding_period: int = 5
        self.tree_version: int = 0

    @property
    def current_horizon(self) -> int:
        """Alias for current_holding_period — financial terminology."""
        return self.current_holding_period

    @current_horizon.setter
    def current_horizon(self, value: int) -> None:
        self.current_holding_period = value

    def to_dict(self) -> dict:
        return {
            "iterations": self.iterations,
            "searches_completed": self.searches_completed,
            "completed_seeds": self.completed_seeds,
            "completed_pools": self.completed_pools,
            "completed_holding_periods": self.completed_holding_periods,
            "best_score": self.best_score,
            "best_formula": self.best_formula,
            "zoo_count": self.zoo_count,
            "timestamp": self.timestamp or datetime.now().isoformat(),
            "elapsed_hours": self.elapsed_hours,
            "current_seed": self.current_seed,
            "current_pool": self.current_pool,
            "current_holding_period": self.current_holding_period,
            "current_horizon": self.current_horizon,  # alias for back-compat
            "tree_version": self.tree_version,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SearchState":
        s = cls()
        s.iterations = data.get("iterations", 0)
        s.searches_completed = data.get("searches_completed", 0)
        s.completed_seeds = data.get("completed_seeds", [])
        s.completed_pools = data.get("completed_pools", [])
        s.completed_holding_periods = data.get("completed_holding_periods", [])
        s.best_score = data.get("best_score", -float("inf"))
        s.best_formula = data.get("best_formula", "")
        s.zoo_count = data.get("zoo_count", 0)
        s.timestamp = data.get("timestamp", "")
        s.elapsed_hours = data.get("elapsed_hours", 0.0)
        s.current_seed = data.get("current_seed", "")
        s.current_pool = data.get("current_pool", "")
        # Accept both names — "current_horizon" is the new alias,
        # "current_holding_period" is the legacy name.
        s.current_holding_period = data.get(
            "current_holding_period",
            data.get("current_horizon", 5),
        )
        s.tree_version = data.get("tree_version", 0)
        return s


class CheckpointManager:
    """
    检查点管理器。

    用法:
        mgr = CheckpointManager("checkpoints/", zoo=my_zoo)
        state = mgr.load() or SearchState()
        # ... run ...
        mgr.save(state)
    """

    def __init__(self, base_dir: str = "checkpoints", checkpoint_dir: str = "", zoo=None):
        if checkpoint_dir:
            base_dir = checkpoint_dir
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.zoo = zoo
        self._start_time = time.time()
        self._tree_lock = threading.RLock()

    def _state_path(self) -> Path:
        return self.base_dir / "search_state.json"

    def _best_path(self) -> Path:
        return self.base_dir / "best_formulas.json"

    def save(self, state_or_phase, **kwargs):
        """保存检查点。
        
        兼容两种调用模式:
        - save(state: SearchState) — engine MCTS 检查点
        - save(phase: str, ...) — smart pipeline 阶段检查点 (旧 _SmartCheckpointer API)
        """
        if isinstance(state_or_phase, SearchState):
            return self._save_state(state_or_phase)
        phase = state_or_phase
        kw = dict(kwargs)
        # Normalize None to default 0 for backward compat with _SmartCheckpointer
        kw.setdefault("round_no", 0)
        if kw.get("round_no") is None:
            kw["round_no"] = 0
        completed = kw.pop("completed_phases", None)
        if completed is not None:
            kw["_latest_completed_phases"] = completed
        return self.save_phase(phase, **kw)

    def _save_state(self, state: SearchState):
        state.timestamp = datetime.now().isoformat()
        state.elapsed_hours = (time.time() - self._start_time) / 3600
        if self.zoo is not None:
            state.zoo_count = len(self.zoo)

        data = state.to_dict()
        tmp = self._state_path().with_suffix(".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        with try_resource_lock("checkpoints") as acquired:
            if not acquired:
                logger.warning("[Checkpoint] _save_state skipped — checkpoints lock contested")
                return
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
            tmp.rename(self._state_path())

    def save_phase(self, phase: str, round_no: int = 0, theme: str = "",
                    zoo_snapshot: int = 0, **extra):
        """Save pipeline phase checkpoint (used by SmartPipeline)."""
        ts = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        # v3.7 MagicMock defense: coerce MagicMock or non-int round_no to 0.
        # Test patches sometimes leak MagicMock objects into round_no,
        # which would crash the `round_no > 0` comparison below.
        try:
            round_no_int = int(round_no) if round_no is not None else 0
        except (TypeError, ValueError):
            round_no_int = 0
        if not isinstance(theme, str):
            theme = ""
        try:
            zoo_snapshot_int = int(zoo_snapshot) if zoo_snapshot is not None else 0
        except (TypeError, ValueError):
            zoo_snapshot_int = 0
        data = {
            "phase": phase,
            "round": round_no_int,
            "theme": theme,
            "zoo_snapshot": zoo_snapshot_int,
            "timestamp": ts,
        }
        fp = self.base_dir / f"smart_pipeline_{datetime.now().strftime('%Y-%m-%d')}.json"
        existing = {}
        try:
            existing = json.loads(fp.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        key = f"{phase}_{theme}_R{round_no_int}" if theme and round_no_int > 0 else f"{phase}_{theme}" if theme else phase
        existing[key] = data
        existing["_latest_phase"] = phase
        for meta_key, meta_val in extra.items():
            if meta_key.startswith("_"):
                existing[meta_key] = meta_val
            else:
                existing[key][meta_key] = meta_val
        tmp = fp.with_suffix(".tmp")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        with try_resource_lock("checkpoints") as acquired:
            if not acquired:
                logger.warning("[Checkpoint] save_phase skipped — checkpoints lock contested")
                return
            tmp.write_text(json.dumps(existing, indent=2, ensure_ascii=False))
            tmp.rename(fp)

    def load_phase(self, path: str) -> dict:
        """Load a phase checkpoint JSON file. Returns dict with all phases."""
        p = Path(path)
        if not p.exists():
            return {}
        try:
            return json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            return {}

    def load(self, path: str = "") -> dict | None:
        """Backward-compat: load phase checkpoint if path given, else engine state."""
        if path:
            return self.load_phase(path)
        return self._load_state()

    def _load_state(self) -> SearchState | None:
        """Load latest engine checkpoint (SearchState)."""
        path = self._state_path()
        if not path.exists():
            return None

        try:
            data = json.loads(path.read_text())
            state = SearchState.from_dict(data)

            # 校验: F_zoo 因子数是否匹配
            if self.zoo is not None and state.zoo_count > len(self.zoo):
                logger.warning(f"  [Checkpoint] 警告: 记录的因子数({state.zoo_count}) "
                               f"大于当前 F_zoo({len(self.zoo)})，可能使用了不同的数据库")
                return None
            return state
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(f"  [Checkpoint] 加载失败: {e}")
            return None

    def save_best(self, entries: list, top_k: int = 20):
        """保存最佳因子快照"""
        path = self._best_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        data = []
        for e in entries[:top_k]:
            # BUG-AUDIT: ``e.metrics.get(k, 0)`` does NOT coalesce a stored
            # ``None`` to 0. The downstream consumer reads the JSON and
            # does arithmetic on the value, so passing None would either
            # be serialised as ``null`` (breaking the loader) or, worse,
            # crash the consumer on ``int + None``. Use ``or 0`` here so
            # any missing / None-typed metric falls through to a default.
            data.append({
                "expression": e.expression,
                "rank_ic": e.metrics.get("rank_ic", 0) or 0,
                "sharpe": e.metrics.get("sharpe", 0) or 0,
                "family": e.operator_family,
            })
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2))

    def list_checkpoints(self) -> list[dict]:
        """列出所有检查点信息"""
        if not self._state_path().exists():
            return []
        data = json.loads(self._state_path().read_text())
        return [{
            "iterations": data.get("iterations", 0),
            "searches": data.get("searches_completed", 0),
            "best_score": data.get("best_score", 0),
            "zoo_count": data.get("zoo_count", 0),
            "timestamp": data.get("timestamp", ""),
            "elapsed_hours": data.get("elapsed_hours", 0),
        }]

    # ──────────────────────────────────────────────
    # MCTS 树版本化持久化
    # ──────────────────────────────────────────────

    TREE_DIR_NAME = "mcts_trees"

    @property
    def tree_dir(self) -> Path:
        p = self.base_dir / self.TREE_DIR_NAME
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _version_path(self) -> Path:
        return self.tree_dir / "version.txt"

    def _tree_file(self, version: int) -> Path:
        return self.tree_dir / f"v{version:06d}.json.gz"

    def next_version(self) -> int:
        """获取下一个版本号并写入 version.txt"""
        with self._tree_lock:
            vp = self._version_path()
            if vp.exists():
                current = int(vp.read_text().strip())
            else:
                current = 0
            current += 1
            # 原子写: .tmp → rename
            tmp = vp.with_suffix(".tmp")
            tmp.write_text(str(current))
            tmp.rename(vp)
            return current

    def last_version(self) -> int:
        """读取最新版本号 (不存在返回 0)"""
        vp = self._version_path()
        if vp.exists():
            return int(vp.read_text().strip())
        return 0

    def save_tree(self, mcts: 'FormulaMCTS',
                  version: int | None = None) -> int:
        """
        保存 MCTS 树到版本化 gzip 文件。

        Args:
            mcts: FormulaMCTS 实例
            version: 指定版本号 (None 则自动递增)

        Returns:
            int: 使用的版本号
        """
        with self._tree_lock:
            if version is None:
                version = self.next_version()
            path = self._tree_file(version)
            tmp = path.with_suffix(".json.gz.tmp")
            mcts.save_tree_file(str(tmp))
            tmp.rename(path)
            return version

    def load_latest_tree(self, zoo: 'AlphaZoo',
                         evaluator=None,
                         llm=None) -> Optional['FormulaMCTS']:
        """加载最新版本的 MCTS 树。无文件或失败返回 None。"""
        from qsearch.engine._formula_mcts import FormulaMCTS
        version = self.last_version()
        if version == 0:
            return None
        path = self._tree_file(version)
        if not path.exists():
            return None
        return FormulaMCTS.load_tree_file(str(path), zoo, evaluator, llm)

    def load_tree_version(self, version: int,
                          zoo: 'AlphaZoo',
                          evaluator=None,
                          llm=None) -> Optional['FormulaMCTS']:
        """加载指定版本的 MCTS 树。"""
        from qsearch.engine._formula_mcts import FormulaMCTS
        path = self._tree_file(version)
        if not path.exists():
            return None
        return FormulaMCTS.load_tree_file(str(path), zoo, evaluator, llm)

    def list_tree_versions(self) -> list[dict]:
        """列出所有树版本信息"""
        if not self.tree_dir.exists():
            return []
        versions = []
        for f in sorted(self.tree_dir.glob("v*.json.gz")):
            stem = f.stem  # "v000001.json"
            try:
                v = int(stem[1:].split(".")[0])
                versions.append({
                    "version": v,
                    "size_mb": round(f.stat().st_size / 1024 / 1024, 2),
                    "mtime": datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
                })
            except (ValueError, IndexError):
                continue
        return versions

    def purge_old_versions(self, keep: int = 5):
        """保留最近 keep 个版本，删除旧的树文件。"""
        versions = self.list_tree_versions()
        versions.sort(key=lambda v: v["version"], reverse=True)
        for v in versions[keep:]:
            path = self._tree_file(v["version"])
            if path.exists():
                path.unlink()
                logger.info(f"  [TreeCP] 删除旧树版本 v{v['version']:06d}")
