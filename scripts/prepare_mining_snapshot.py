"""Stage the portable qdata publication for hosted mining, without a writable lake."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from qsearch.data.provider import _DEFAULT_ALT_DATASETS, TUSHARE_TO_QDATA_DATASET

REQUIRED = {"trading_calendar", "stock_daily", "adj_factor"}
TABLES = REQUIRED | {"stock_valuation"} | {TUSHARE_TO_QDATA_DATASET[x] for x in _DEFAULT_ALT_DATASETS}
FILES = ("_COMMITTED", "data.parquet", "provenance.json", "field_state.parquet")


def plan(doc: dict, sid: str, start: date) -> dict[str, str]:
    """Keep snapshot-wide adjustment anchors. Daily auxiliary tables are date-pruned."""
    if doc.get("snapshot_id") != sid or doc.get("status") != "COMMITTED":
        raise ValueError("Uncommitted or inconsistent snapshot")
    seen = set()
    versions = {}
    for part in doc["partitions"]:
        name = part["dataset"]
        if name not in TABLES:
            continue
        year, version = part["partition_value"], part["version_id"]
        base = f"canonical/dataset={name}/partition={year}/version={version}"
        if (
            not re.fullmatch("all|[0-9]{4}", year)
            or not re.fullmatch("v_[0-9a-f]{24}", version)
            or part["path"] != base
            or (name, year) in seen
        ):
            raise ValueError("Invalid or duplicate canonical partition")
        seen.add((name, year))
        if name not in REQUIRED and year != "all" and int(year) < start.year:
            continue
        versions[base] = version
    if not REQUIRED.issubset({name for name, _ in seen}):
        raise ValueError("Missing price, adjustment or trading calendar data")
    return versions


def verify(root: Path, versions: dict[str, str]) -> None:
    for base, version in versions.items():
        folder = root / base
        marker = (folder / "_COMMITTED").read_text().strip()
        with (folder / "data.parquet").open("rb") as src:
            digest = hashlib.file_digest(src, "sha256").hexdigest()
        if marker != digest or version != "v_" + digest[:24]:
            raise ValueError(f"Partition integrity check failed for {base}")


def prepare(remote: str, root: Path, start: date) -> str:
    def read(key: str) -> bytes:
        return subprocess.check_output(["rclone", "cat", f"{remote}/{key}"], timeout=180)

    sid = read("snapshots/CURRENT").decode().strip()
    if not re.fullmatch(r"snap_[0-9]{14}_[a-f0-9]{10}", sid):
        raise ValueError("Invalid snapshot pointer")
    raw = read(f"snapshots/{sid}.json")
    versions = plan(json.loads(raw), sid, start)
    root.mkdir(parents=True, exist_ok=False)
    listing = root / "required.txt"
    listing.write_text("".join(f"{base}/{file}\n" for base in versions for file in FILES))
    print(f"Staging {len(versions)} partitions from {sid}", flush=True)
    subprocess.run(
        ["rclone", "copy", remote, str(root), "--files-from-raw", str(listing), "--no-traverse",
         "--transfers", "4", "--checkers", "6", "--tpslimit", "8", "--retries", "4", "--stats", "30s"],
        check=True, timeout=2400,
    )
    verify(root, versions)
    snapshots = root / "snapshots"
    snapshots.mkdir()
    (snapshots / f"{sid}.json").write_bytes(raw)
    (snapshots / "CURRENT").write_text(sid + "\n")
    return sid


if __name__ == "__main__":
    from datetime import datetime

    temp = Path(os.environ["RUNNER_TEMP"])
    start = datetime.now(ZoneInfo("Asia/Shanghai")).date() - timedelta(days=730)
    lake = temp / "mining-lake"
    snapshot = prepare(os.environ["GDRIVE_LAKE_PATH"].rstrip("/"), lake, start)
    (temp / "mining.json").write_text(json.dumps({"start_date": start.isoformat()}))
    with Path(os.environ["GITHUB_ENV"]).open("a") as env:
        print(f"QDATA_ROOT={lake}", file=env)
        print(f"QDATA_SNAPSHOT_ID={snapshot}", file=env)
