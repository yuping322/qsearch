from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


class ReviewSourceError(RuntimeError):
    """Raised when an immutable run cannot be safely used for reporting."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class RunSource:
    path: Path
    manifest: dict[str, Any]
    manifest_sha256: str
    warnings: tuple[str, ...]

    @classmethod
    def open(cls, path: Path, verify_hashes: bool = True) -> "RunSource":
        path = path.expanduser().resolve()
        manifest_path = path / "manifest.json"
        if not manifest_path.exists():
            raise ReviewSourceError(f"manifest.json is required: {path}")
        manifest = _read_json(manifest_path, {})
        if not isinstance(manifest, dict):
            raise ReviewSourceError("manifest.json must contain an object")
        warnings: list[str] = []
        artifacts = manifest.get("artifacts", {})
        if not isinstance(artifacts, dict):
            warnings.append("ARTIFACT_HASHES_MISSING")
            artifacts = {}
        if verify_hashes:
            for relative, expected in artifacts.items():
                artifact = path / relative
                if not artifact.exists():
                    raise ReviewSourceError(f"manifest artifact is missing: {relative}")
                actual = _sha256(artifact)
                if actual != expected:
                    raise ReviewSourceError(f"artifact hash mismatch: {relative}")
        if not manifest.get("run_id"):
            warnings.append("RUN_ID_MISSING")
        return cls(path, manifest, _sha256(manifest_path), tuple(warnings))

    @property
    def run_id(self) -> str:
        return str(self.manifest.get("run_id", self.path.name))

    @property
    def strategy_ids(self) -> list[str]:
        return [str(item["strategy_id"]) for item in self.manifest.get("strategies", [])]

    def optional_json(self, name: str, default: Any = None) -> Any:
        return _read_json(self.path / name, default)

    def optional_csv(self, name: str) -> pd.DataFrame:
        path = self.path / name
        return pd.read_csv(path) if path.exists() else pd.DataFrame()

    def optional_parquet(self, name: str) -> pd.DataFrame:
        path = self.path / name
        return pd.read_parquet(path) if path.exists() else pd.DataFrame()

    def strategy_path(self, strategy_id: str) -> Path:
        path = self.path / "strategies" / strategy_id
        if not path.is_dir():
            # Compatibility with the original standalone review-packet layout.
            path = self.path / strategy_id
        if not path.is_dir():
            raise ReviewSourceError(f"strategy directory is missing: {strategy_id}")
        return path

    def strategy_artifact_path(self, strategy_id: str, name: str) -> Path:
        """Resolve strategy artifacts from either legacy or scenario-scoped runs."""
        strategy_dir = self.strategy_path(strategy_id)
        direct = strategy_dir / name
        if direct.exists():
            return direct

        scenarios_dir = strategy_dir / "scenarios"
        if not scenarios_dir.is_dir():
            return direct
        primary = str(self.manifest.get("primary_scenario", "")).strip()
        if primary:
            return scenarios_dir / primary / name
        scenarios = sorted(path for path in scenarios_dir.iterdir() if path.is_dir())
        if len(scenarios) == 1:
            return scenarios[0] / name
        if len(scenarios) > 1:
            raise ReviewSourceError(
                f"primary_scenario is required to resolve {strategy_id}/{name}; "
                f"found {len(scenarios)} scenarios"
            )
        return direct

    def strategy_parquet(self, strategy_id: str, name: str) -> pd.DataFrame:
        path = self.strategy_artifact_path(strategy_id, name)
        return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def load_paper_source(path: Path | None) -> RunSource | None:
    if path is None:
        return None
    return RunSource.open(path)


def json_safe(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (pd.Int64Dtype,)):
        return int(value)
    if pd.isna(value) if not isinstance(value, (list, dict, tuple)) else False:
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def records(frame: pd.DataFrame, limit: int | None = None) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    out = frame.head(limit) if limit else frame
    return [
        {str(key): json_safe(value) for key, value in row.items()}
        for row in out.to_dict(orient="records")
    ]
