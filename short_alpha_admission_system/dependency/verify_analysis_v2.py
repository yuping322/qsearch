#!/usr/bin/env python3
"""Verify the locked analysis_v2 artifact and short-alpha API contract."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import yaml


PROJECT_DIR = Path(__file__).resolve().parents[1]
LOCK_PATH = PROJECT_DIR / "dependency" / "analysis_v2.lock.yaml"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    lock = yaml.safe_load(LOCK_PATH.read_text())
    artifact = lock["artifact"]
    wheel = PROJECT_DIR.parent / artifact["path"]
    actual_hash = sha256(wheel)
    if actual_hash != artifact["sha256"]:
        raise RuntimeError(
            f"analysis_v2 wheel hash mismatch: {actual_hash} != {artifact['sha256']}"
        )

    with tempfile.TemporaryDirectory(prefix="analysis_v2_verify_") as temp_dir:
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(temp_dir)
        sys.path.insert(0, temp_dir)

        import analysis_v2
        from analysis_v2.integrations.short_alpha import (
            calculate_metrics,
            get_contract_info,
        )

        info = get_contract_info()
        expected_package = lock["reference_source"]["declared_version"]
        expected_api = lock["bridge"]["contract_version"]
        if info.package_version != expected_package or info.api_version != expected_api:
            raise RuntimeError(
                "analysis_v2 contract mismatch: "
                f"package={info.package_version}/{expected_package}, "
                f"api={info.api_version}/{expected_api}"
            )

        metrics = calculate_metrics(
            pd.Series([0.01, -0.02, 0.03, 0.0]), risk_free_rate=0.0
        )
        result = {
            "status": "ok",
            "module": analysis_v2.__file__,
            "wheel": str(wheel),
            "sha256": actual_hash,
            "package_version": info.package_version,
            "api_version": info.api_version,
            "smoke_total_return": metrics.total_return,
        }
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
