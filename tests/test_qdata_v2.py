"""Exercise the production reader against a portable publication without DuckDB."""

import pandas as pd
import pytest


@pytest.fixture
def lake(tmp_path, monkeypatch):
    monkeypatch.delenv("QDATA_SNAPSHOT_ID", raising=False)
    pytest.importorskip("qdata", minversion="2.0")
    from qdata.ingestion import IngestionService

    service = IngestionService(tmp_path)
    service.register_contracts()
    dates = pd.date_range("2026-12-24", periods=2)
    keys = {"symbol": ["000001.SZ"] * 2, "date": dates}
    frames = {
        "stock_daily": pd.DataFrame(
            {
                **keys,
                "open": 10.0,
                "high": 11.0,
                "low": 9.0,
                "close": [10.0, 11.0],
                "amount": 100000.0,
                "volume": 10000.0,
                "adjust": "none",
            }
        ),
        "adj_factor": pd.DataFrame({**keys, "adj_factor": [1.0, 2.0]}),
        "trading_calendar": pd.DataFrame({"date": dates, "is_trading_day": True}),
        "stock_valuation": pd.DataFrame(
            {
                **keys,
                "pub_date": [dates[0], dates[1] + pd.Timedelta(days=1)],
                "market_cap": 250000.0,
                "circulating_market_cap": 100000.0,
                "pb_ratio": [1.0, 99.0],
            }
        ),
        "finance_indicators": pd.DataFrame(
            {
                "symbol": keys["symbol"],
                "report_date": pd.Timestamp("2026-09-30"),
                "pub_date": dates,
                "roe": [12.0, 999.0],
            }
        ),
    }
    parts = []
    for name, frame in frames.items():
        rec = service.materializer.materialize(name, "2026", frame)
        parts.append({"dataset": name, "partition_value": "2026", "version_id": rec["version_id"], "path": rec["path"]})
    sid = service.catalog.create_snapshot(parts)
    (tmp_path / "catalog").rename(tmp_path / "offline")
    old = tmp_path / "market_data" / "daily" / "stock_daily"
    old.mkdir(parents=True)
    frames["stock_daily"].assign(close=777.0).to_parquet(old / "2026.parquet")
    return tmp_path, sid


def test_real_v2_price_and_financials(lake, monkeypatch):
    from qsearch.data.provider import DataProvider

    root, sid = lake
    monkeypatch.delenv("QDATA_ROOT", raising=False)
    monkeypatch.setenv("QDATA_MARKET_DATA_DIR", str(root / "market_data"))
    reader = DataProvider()
    assert reader.get_data_info()["snapshot_id"] == sid
    (root / "snapshots/CURRENT").rename(root / "old")
    prices = reader.load_price_data(start_date="2026-12-24", end_date="2026-12-25")
    assert prices.close.tolist() == [10.0, 22.0]
    assert prices.total_mv.dropna().tolist() == [25.0]
    assert prices.pb.dropna().tolist() == [1.0]
    assert reader.load_fundamental_data(prices, fields=["roe"]).roe.tolist() == [12.0, 999.0]
    with pytest.raises(FileNotFoundError):
        DataProvider(root).get_data_info()
    monkeypatch.setenv("QDATA_SNAPSHOT_ID", sid)
    assert DataProvider(root).get_data_info()["snapshot_id"] == sid
    path = next(p for p in (root / "canonical").rglob("data.parquet") if "stock_daily" in str(p))
    path.rename(root / "lost")
    with pytest.raises(RuntimeError, match="PARTITION_UNREADABLE"):
        reader.load_price_data()
