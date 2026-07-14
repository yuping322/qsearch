from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "short_alpha_admission_system" / "tools" / "freeze_legacy_baseline.py"


def load_module():
    spec = importlib.util.spec_from_file_location("freeze_legacy_baseline", SCRIPT)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_file_fingerprint_is_content_sensitive(tmp_path: Path) -> None:
    module = load_module()
    path = tmp_path / "input.txt"
    path.write_text("alpha", encoding="utf-8")
    first = module.fingerprint_file(path)
    path.write_text("beta", encoding="utf-8")
    second = module.fingerprint_file(path)
    assert first["sha256"] != second["sha256"]
    assert second["size"] == 4


def test_canonical_json_ignores_mapping_order() -> None:
    module = load_module()
    left = module.sha256_bytes(module.canonical_json({"b": 2, "a": 1}))
    right = module.sha256_bytes(module.canonical_json({"a": 1, "b": 2}))
    assert left == right


def test_existing_run_id_is_never_overwritten(tmp_path: Path) -> None:
    module = load_module()
    run_id = "already_frozen"
    (tmp_path / run_id).mkdir()
    config = module.LegacyRunConfig(
        start="2021-01-01",
        end=None,
        cost=0.0015,
        universe="CSI1000",
        e5c_top_pct=0.30,
        e5c_hold_days=10,
        moneyflow_top_n=30,
        moneyflow_hold_days=5,
        min_amount_cny=20_000_000,
        factor_dir=str(module.DEFAULT_FACTOR_DIR),
        market_dir=str(module.DEFAULT_MARKET_DIR),
    )
    try:
        module.freeze(run_id, config, tmp_path, Path(sys.executable), 1)
    except FileExistsError:
        pass
    else:
        raise AssertionError("freeze must refuse to overwrite an existing run")
