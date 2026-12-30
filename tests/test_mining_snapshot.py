"""Exercise hosted snapshot pinning and ensure there is no implicit mock run."""

import hashlib
import json
import shutil
from datetime import date
from pathlib import Path

import pytest
import yaml

from scripts import prepare_mining_snapshot as stage

SID = "snap_20261229123000_0123456789"
START = date(2025, 1, 1)


def partition(name, year="2026"):
    version = "v_" + hashlib.sha256(name.encode()).hexdigest()[:24]
    path = f"canonical/dataset={name}/partition={year}/version={version}"
    return dict(dataset=name, partition_value=year, version_id=version, path=path)


def publication():
    return dict(snapshot_id=SID, status="COMMITTED", partitions=[partition(n) for n in sorted(stage.REQUIRED)])


def test_pin_and_check_raw_bytes(tmp_path, monkeypatch):
    doc = publication()
    src = tmp_path / "source"
    for part in doc["partitions"]:
        folder = src / part["path"]
        folder.mkdir(parents=True)
        contents = part["dataset"].encode()
        (folder / "data.parquet").write_bytes(contents)
        (folder / "_COMMITTED").write_text(hashlib.sha256(contents).hexdigest())

    def read(cmd, **kwargs):
        return SID.encode() if cmd[-1].endswith("CURRENT") else json.dumps(doc).encode()

    def copy(cmd, **kwargs):
        assert cmd[:3] == ["rclone", "copy", "gdrive:lake"]
        for key in Path(cmd[cmd.index("--files-from-raw") + 1]).read_text().splitlines():
            if (src / key).exists():
                (Path(cmd[3]) / key).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / key, Path(cmd[3]) / key)

    monkeypatch.setattr(stage.subprocess, "check_output", read)
    monkeypatch.setattr(stage.subprocess, "run", copy)
    root = tmp_path / "staged"
    assert stage.prepare("gdrive:lake", root, START) == SID
    assert (root / "snapshots/CURRENT").read_text().strip() == SID
    assert json.loads((root / f"snapshots/{SID}.json").read_text()) == doc
    (src / doc["partitions"][0]["path"] / "data.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        stage.prepare("gdrive:lake", tmp_path / "broken", START)
    assert not (tmp_path / "broken/snapshots/CURRENT").exists()


def test_plan_keeps_full_adjustment_history():
    doc = publication()
    doc["partitions"].extend([partition("adj_factor", "2016"), partition("stock_valuation", "2016")])
    selected = stage.plan(doc, SID, START)
    assert partition("adj_factor", "2016")["path"] in selected
    assert partition("stock_valuation", "2016")["path"] not in selected


@pytest.mark.parametrize("problem", ["duplicate", "missing", "traversal", "uncommitted", "switched"])
def test_bad_publication_rejected(problem):
    doc = publication()
    if problem == "duplicate":
        doc["partitions"].append(doc["partitions"][0])
    elif problem == "missing":
        doc["partitions"].pop()
    elif problem == "traversal":
        doc["partitions"][0]["path"] = "../other"
    elif problem == "uncommitted":
        doc["status"] = "PENDING"
    else:
        doc["snapshot_id"] = "other"
    with pytest.raises(ValueError):
        stage.plan(doc, SID, START)


def test_real_workflow_has_no_synthetic_fallback():
    root = Path(__file__).parents[1] / ".github/workflows"
    steps = yaml.safe_load((root / "routine-mining.yml").read_text())["jobs"]["mine"]["steps"]
    command = next(s["run"] for s in steps if s.get("id") == "run_routine")
    assert 'if [[ "$DRY_RUN" == true ]]; then' in command
    assert command.count("--dry-run") == 1
    assert "LLM=none" in command and ".used_synthetic_data == false" in command
    monitor = (root / "routine-factor-monitor.yml").read_text()
    assert "falling back to --dry-run" not in monitor
