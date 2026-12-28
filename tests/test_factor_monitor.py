"""Tests for representative factor-compute effectiveness & decay monitoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from qsearch.cli.__main__ import main as cli_main
from qsearch.routine.factor_monitor import (
    FactorMonitor,
    FactorMonitorConfig,
    RepresentativeFactorSpec,
    _create_coarse_lake_provider_class,
    build_eligibility_panel,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_representative_config_exists_and_matches_fc_catalog() -> None:
    fc = pytest.importorskip("factor_compute")
    cfg_path = REPO_ROOT / "configs" / "fc_representative_factors.yaml"
    assert cfg_path.exists()
    cfg = FactorMonitorConfig.from_yaml(cfg_path)
    assert len(cfg.factors) >= 20
    names = [f.name for f in cfg.factors]
    assert len(names) == len(set(names)), "Duplicate factor names in config"
    for spec in cfg.factors:
        sp = fc.CATALOG.get(spec.name)
        assert sp.status == "active", f"Factor {spec.name} is not active: {sp.status}"


def test_coarse_lake_provider_hfq_industry_turnover_and_st(tmp_path: Path) -> None:
    pytest.importorskip("factor_compute")
    (tmp_path / "daily").mkdir()
    (tmp_path / "meta").mkdir()

    dates = pd.bdate_range("2025-01-02", periods=5)
    syms = ["000001.SZ", "000002.SZ"]
    rows_daily = []
    rows_adj = []
    rows_val = []
    for i, dt in enumerate(dates):
        for s_idx, sym in enumerate(syms):
            raw_close = 10.0 + i + s_idx * 5.0
            adj_f = 2.0 if s_idx == 0 else 1.5
            rows_daily.append(
                {
                    "symbol": sym,
                    "date": dt,
                    "open": raw_close,
                    "high": raw_close + 0.5,
                    "low": raw_close - 0.5,
                    "close": raw_close,
                    "pre_close": raw_close - 0.2,
                    "volume": 1000.0 if not (s_idx == 1 and i == 2) else 0.0,
                    "amount": 10000.0,
                    "turnover_rate": np.nan,
                    "adjust": "none",
                }
            )
            rows_adj.append({"symbol": sym, "date": dt, "adj_factor": adj_f})
            rows_val.append(
                {
                    "symbol": sym,
                    "date": dt,
                    "pub_date": dt,
                    "market_cap": 1e9,
                    "pb_ratio": 1.2,
                    "turnover_ratio": 1.5 + 0.1 * i,
                }
            )
    (tmp_path / "daily" / "stock_daily").mkdir(parents=True)
    (tmp_path / "daily" / "adj_factor").mkdir(parents=True)
    (tmp_path / "daily" / "stock_valuation").mkdir(parents=True)
    pd.DataFrame(rows_daily).to_parquet(
        tmp_path / "daily" / "stock_daily" / "2025_01.parquet", index=False
    )
    pd.DataFrame(rows_adj).to_parquet(
        tmp_path / "daily" / "adj_factor" / "2025_Q1.parquet", index=False
    )
    pd.DataFrame(rows_val).to_parquet(
        tmp_path / "daily" / "stock_valuation" / "2025_01.parquet", index=False
    )
    pd.DataFrame(
        [
            {"symbol": "000001.SZ", "industry": "银行"},
            {"symbol": "000002.SZ", "industry": "医药"},
        ]
    ).to_parquet(tmp_path / "meta" / "stock_info.parquet", index=False)
    name_hist = pd.DataFrame(
        [
            {
                "symbol": "000001.SZ",
                "effective_date": dates[1],
                "end_date": dates[3],
                "new_name": "*ST平安",
            }
        ]
    )
    name_hist.to_parquet(tmp_path / "meta" / "name_history.parquet", index=False)

    provider_cls = _create_coarse_lake_provider_class()
    provider = provider_cls(tmp_path, min_shard_year=2025)

    close_hfq = provider.load("daily.close", None, None, 0)
    assert np.isclose(close_hfq.loc[dates[0], "000001.SZ"], 20.0)
    assert np.isclose(close_hfq.loc[dates[0], "000002.SZ"], 22.5)

    ind = provider.load("industry.sw_l1", None, None, 0)
    assert ind.loc[dates[0], "000001.SZ"] == "银行"
    assert ind.loc[dates[0], "000002.SZ"] == "医药"

    to = provider.load("daily.turnover_rate", None, None, 0)
    assert np.isclose(to.loc[dates[0], "000001.SZ"], 1.5)

    vol = provider.load("daily.volume", None, None, 0)
    elig = build_eligibility_panel(close_hfq, vol, name_hist, min_listing_days=1, exclude_st=True)
    # ST exclusion on dates[1..3] for 000001.SZ, open on dates[0] and dates[4].
    assert bool(elig.loc[dates[0], "000001.SZ"]) is True
    assert bool(elig.loc[dates[2], "000001.SZ"]) is False
    assert bool(elig.loc[dates[4], "000001.SZ"]) is True
    # Suspended zero-volume exclusion on dates[2] for 000002.SZ.
    assert bool(elig.loc[dates[2], "000002.SZ"]) is False


def test_factor_monitor_dry_run_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("factor_compute")
    pytest.importorskip("factor_evaluation")

    cfg = FactorMonitorConfig(
        factors=(
            RepresentativeFactorSpec(
                name="ind_neutral_div_yield_ttm",
                label="行业中性股息率",
                family="价值与质量",
                role="unconditional",
            ),
            RepresentativeFactorSpec(
                name="ind_neutral_low_vol_60d",
                label="行业中性60D低波动",
                family="低波与防御",
                role="unconditional",
            ),
            RepresentativeFactorSpec(
                name="amount_stability_20d",
                label="20D成交额稳定性",
                family="量价微结构",
                role="unconditional",
            ),
        ),
        horizon=5,
        entry_shift=1,
        groups=5,
        min_observations=15,
        min_dates=10,
        output_dir=str(tmp_path / "mon_out"),
        dry_run=True,
        seed=7,
    )
    res = FactorMonitor(cfg).run()

    assert res.report_path.exists()
    assert res.summary_path.exists()
    assert res.table_path.exists()
    assert res.daily_ic_path.exists()

    summary = json.loads(res.summary_path.read_text(encoding="utf-8"))
    assert summary["used_synthetic_data"] is True
    assert summary["ok_factors"] == 3
    assert summary["error_factors"] == 0
    assert summary["latest_regime"] in ("RISK_ON", "NEUTRAL", "RISK_OFF", "STRESS")

    md = res.report_path.read_text(encoding="utf-8")
    assert "核心有效性变化总表" in md
    assert "分年度 RankIC 轨迹" in md
    assert "4 轴市场状态条件 RankIC" in md

    # Confirm decaying dividend yield proxy shows negative ΔIC or non-HEALTHY status.
    dv_row = res.table.loc[res.table["name"] == "ind_neutral_div_yield_ttm"].iloc[0]
    assert dv_row["delta_ic_1y_vs_base"] < 0.0
    assert dv_row["health_status"] in ("DEGRADING", "BROKEN")


def test_factor_monitor_fails_closed_without_data_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("QDATA_MARKET_DATA_DIR", raising=False)
    monkeypatch.delenv("QDATA_ROOT", raising=False)
    monkeypatch.delenv("QUANT_DATA_PLATFORM_ROOT", raising=False)
    cfg = FactorMonitorConfig(
        factors=(RepresentativeFactorSpec(name="ind_neutral_low_vol_60d"),),
        output_dir=str(tmp_path / "fail"),
        dry_run=False,
    )
    with pytest.raises(RuntimeError, match="data lake directory"):
        FactorMonitor(cfg).run()


def test_cli_monitor_factors_dry_run_and_workflow_yaml(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    pytest.importorskip("factor_compute")
    pytest.importorskip("factor_evaluation")

    rc = cli_main(
        [
            "monitor-factors",
            "--config",
            str(REPO_ROOT / "configs" / "fc_representative_factors.yaml"),
            "--factors",
            "ind_neutral_low_vol_60d,amount_stability_20d",
            "--horizon",
            "5",
            "--output-dir",
            str(tmp_path / "cli_mon"),
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok_factors"] == 2
    assert Path(payload["report_path"]).exists()

    wf_path = REPO_ROOT / ".github" / "workflows" / "routine-factor-monitor.yml"
    assert wf_path.exists()
    wf_data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    assert isinstance(wf_data, dict)
    assert "jobs" in wf_data
