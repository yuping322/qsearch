"""Push factors to QuantGPT Cloud.

Consolidates:
  - scripts/push_top_factors.py  → PushService.top()
  - scripts/push_inverted_hs300.py  → PushService.inverted()
  - scripts/daily_factor_push.py  → PushService.daily()

All three are wrappers around the QuantGPT Cloud API (CloudClient) with
different selection rules:
  - top:        highest |rank_ic| from local, full metric_path, mappable pool
  - inverted:   rank_ic < -0.02 in hs300, with -1 * expression negation
  - daily:      refresh latest trading day for any cloud-accepted factor

The cloud credentials are read from QUANTGPT_CLOUD_API_KEY at runtime —
no env mutation at import time (preserves dotenv flow from legacy scripts).
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from qsearch.zoo_admin._db import open_db
from qsearch.zoo_admin.report import now_iso

logger = logging.getLogger(__name__)

# ── Constants shared across push modes ──
CLOUD_VALID_UNIVERSES = {"hs300", "csi500", "csi1000"}
MIN_RANK_IC = 0.01
MIN_TRADING_DAYS = 120
UPLOAD_BATCH_SIZE = 10
START_DATE = "2024-06-01"
END_DATE = os.environ.get("QUANTGPT_END_DATE", "2026-05-25")

POOL_TO_CLOUD_UNIVERSE: dict[str, str] = {
    "hs300": "hs300",
    "csi500": "csi500",
    "csi1000": "csi1000",
    "all_a": "csi1000",
}

_ACCEPTS_UPLOAD = frozenset({"draft", "ready", "rejected"})
FACTOR_PAGE_LIMIT = 100
REQUEST_SLEEP = 0.2
SAFETY_BUFFER_DAYS = 60
_UPLOAD_BATCH_MAX_DAYS = 500

_market_cache: dict = {}


def _map_universe(stock_pool: str) -> str | None:
    return POOL_TO_CLOUD_UNIVERSE.get(stock_pool)


# ═══════════════════════════════════════════════════════════════════════
# Step 1: query_top_factors (push top N by rank_ic)
# ═══════════════════════════════════════════════════════════════════════


def query_top_factors(
    db_path: str,
    top_n: int = 10,
    stock_pool: str | None = None,
    min_ir: float = 0.0,
    min_calibrated_ic: float = 0.0,
) -> list[dict]:
    """Return top-N factors by rank_ic (full metric_path, mappable universe)."""
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.core.calibration import calibrate_ic, calibrate_ir

    zoo = AlphaZoo(db_path)
    candidates = []
    for entry in zoo._entries.values():
        metrics = entry.metrics
        if metrics.get("metric_path") not in ("full", "l0_only"):
            continue
        if abs(metrics.get("rank_ic", 0) or 0) < MIN_RANK_IC:
            continue
        if stock_pool and entry.stock_pool != stock_pool:
            continue
        if min_ir > 0 and abs(metrics.get("ic_ir", 0) or 0) < min_ir:
            continue
        ric = metrics.get("rank_ic", 0) or 0
        iir = metrics.get("ic_ir", 0) or 0
        cic = metrics.get("calibrated_ic") or calibrate_ic(ric, pool=entry.stock_pool)
        cir = metrics.get("calibrated_ir") or calibrate_ir(iir)
        if min_calibrated_ic > 0 and abs(cic) < min_calibrated_ic:
            continue
        cloud_universe = _map_universe(entry.stock_pool)
        if cloud_universe is None:
            logger.info("Skipping %s: stock_pool=%s not mappable",
                        entry.id[:8], entry.stock_pool)
            continue
        candidates.append({
            "id": entry.id,
            "expression": entry.expression,
            "stock_pool": entry.stock_pool,
            "cloud_universe": cloud_universe,
            "rank_ic": ric,
            "ic_ir": iir,
            "calibrated_ic": cic,
            "calibrated_ir": cir,
            "sharpe": metrics.get("sharpe", 0) or 0,
            "turnover": metrics.get("turnover", 0) or 0,
            "name": entry.expression[:80],
        })

    candidates.sort(key=lambda f: abs(f["rank_ic"]), reverse=True)
    selected = candidates[:top_n]
    logger.info(
        "Selected %d/%d candidates (pool=%s, min_ir=%.2f, min_cal_ic=%.3f) from %d entries",
        len(selected), len(candidates), stock_pool or "all", min_ir, min_calibrated_ic,
        len(zoo._entries),
    )
    for i, f in enumerate(selected, 1):
        logger.info("  %2d. rank_ic=%.4f cal_ic=%.3f ic_ir=%.2f pool=%s → cloud=%s | %s...",
                    i, f["rank_ic"], f["calibrated_ic"], f["ic_ir"], f["stock_pool"],
                    f["cloud_universe"], f["expression"][:60])
    zoo._conn.close()
    return selected


# ═══════════════════════════════════════════════════════════════════════
# Step 2: compute_factor_values (cross-sectional)
# ═══════════════════════════════════════════════════════════════════════


def compute_factor_values(expression: str, universe: str) -> list[dict] | None:
    """Compute cross-sectional factor values for an expression on a universe
    over [START_DATE, END_DATE]. Returns list of {date, values: {symbol: float}}.
    """
    from qsearch.data.market import MarketDataFetcher, get_universe
    from qsearch.lib.expression import parse_expression
    from qsearch.data.fundamentals import detect_fundamental_vars, enrich_market_data
    from qsearch.services.offline.backtest import api_context

    try:
        with api_context():
            if universe in _market_cache:
                df, stocks = _market_cache[universe]
                logger.info("  (reusing cached market data for %s)", universe)
            else:
                fetcher = MarketDataFetcher()
                stocks = get_universe(universe)
                if not stocks:
                    logger.warning("  ⚠ Empty universe: %s", universe)
                    return None
                logger.info("  Fetching market data for %s (%d stocks) [%s → %s]...",
                            universe, len(stocks), START_DATE, END_DATE)
                df = fetcher.fetch_stocks(stocks, START_DATE, END_DATE)
                if df is None or df.empty:
                    logger.warning("  ⚠ No market data for %s", universe)
                    return None
                _market_cache[universe] = (df, stocks)

            factor_fn = parse_expression(expression)
            fund_vars = detect_fundamental_vars(expression)
            if fund_vars:
                logger.info("  Enriching with fundamental vars: %s", fund_vars)
                df = enrich_market_data(df, fund_vars, stocks, START_DATE, END_DATE)

            logger.info("  Evaluating expression...")
            factor_values = factor_fn(df)
            df["factor_value"] = factor_values

            result_df = df[["trade_date", "stock_code", "factor_value"]].copy()
            result_df = result_df.dropna(subset=["factor_value"])
            result_df = result_df[result_df["trade_date"] >= START_DATE]

            dates_data = []
            for trade_date, group in result_df.groupby("trade_date"):
                values = {}
                for _, row in group.iterrows():
                    val = row["factor_value"]
                    if np.isfinite(val):
                        values[row["stock_code"]] = round(float(val), 6)
                if values:
                    dates_data.append({
                        "date": str(trade_date).split(" ")[0],
                        "values": values,
                    })
            logger.info("  → %d trading days with values", len(dates_data))
            return dates_data
    except Exception as e:
        logger.warning("  ⚠ Factor value computation failed: %s", e)
        return None


# ═══════════════════════════════════════════════════════════════════════
# Step 3: upload_factor
# ═══════════════════════════════════════════════════════════════════════


def _get_cloud_universe_stocks(universe: str) -> set[str] | None:
    try:
        from qsearch.data.market import get_universe
        return set(get_universe(universe))
    except Exception:
        return None


def _filter_day_to_universe(day: dict, universe_stocks: set[str]) -> dict:
    return {
        "date": day["date"],
        "values": {k: v for k, v in day["values"].items() if k in universe_stocks},
    }


def _convert_batch(batch: list[dict]) -> list[dict]:
    from qsearch.infra.cloud_client import _convert_day
    return [_convert_day(d) for d in batch]


def upload_factor(client, factor: dict, data: list[dict]) -> dict | None:
    """Create → upload values → submit for a single factor. Returns validation result."""
    expression = factor["expression"]
    cloud_universe = factor["cloud_universe"]
    name = expression[:80]
    rank_ic = factor["rank_ic"]
    ic_ir = factor["ic_ir"]

    cloud_stocks = _get_cloud_universe_stocks(cloud_universe)
    if cloud_stocks:
        data = [_filter_day_to_universe(d, cloud_stocks) for d in data]
        data = [d for d in data if d["values"]]
        logger.info("  Filtered to %d cloud universe stocks (from %s)",
                    len(cloud_stocks), cloud_universe)

    logger.info("  Creating cloud factor: %s (universe=%s)...", name[:60], cloud_universe)
    try:
        created = client.create_factor(
            name=name, universe=cloud_universe, expression=expression,
            claimed_ic_mean=rank_ic, claimed_ic_ir=ic_ir,
        )
    except Exception as e:
        logger.error("  ❌ Create failed: %s", e)
        return None

    factor_id = created["id"]
    logger.info("  Created → %s", factor_id[:12])

    total = len(data)
    batch_size = UPLOAD_BATCH_SIZE
    avg_stocks = sum(len(d["values"]) for d in data[:5]) / min(5, len(data)) if data else 0
    if avg_stocks > 2000:
        batch_size = 5
        logger.info("  Large universe (%d stocks avg), using batch_size=%d", int(avg_stocks), batch_size)

    for i in range(0, total, batch_size):
        batch = data[i:i + batch_size]
        converted = _convert_batch(batch)
        try:
            client.upload_values(factor_id, converted)
        except Exception as e:
            logger.error("  ❌ Upload batch %d/%d failed: %s",
                         i // batch_size + 1, (total + batch_size - 1) // batch_size, e)
            return None
    logger.info("  Uploaded %d days in %d batches", total, (total + batch_size - 1) // batch_size)

    if total < MIN_TRADING_DAYS:
        logger.warning("  ⚠ Only %d trading days (< %d), skipping submit", total, MIN_TRADING_DAYS)
        return {"status": "insufficient_data", "days": total}

    logger.info("  Submitting for validation...")
    try:
        return client.submit_factor(factor_id)
    except Exception as e:
        logger.error("  ❌ Submit failed: %s", e)
        return None


def get_existing_cloud_expressions(client) -> set[str]:
    """Fetch existing factor expressions from cloud to avoid duplicates."""
    exprs: set[str] = set()
    try:
        offset = 0
        page_size = FACTOR_PAGE_LIMIT
        resp = client._request("get", f"/api/v1/factors?limit={page_size}")
        if not resp.ok:
            return set()
        payload = resp.json()
        for f in payload.get("factors", []):
            e = f.get("expression")
            if e:
                exprs.add(e)
        total = payload.get("count") or payload.get("total") or 0
        while len(exprs) < total and offset < total:
            offset += page_size
            resp = client._request("get", f"/api/v1/factors?limit={page_size}&offset={offset}")
            if not resp.ok:
                break
            payload = resp.json()
            new_factors = payload.get("factors", [])
            if not new_factors:
                break
            for f in new_factors:
                e = f.get("expression")
                if e:
                    exprs.add(e)
    except Exception as e:
        logger.warning("Failed to fetch existing cloud expressions: %s", e)
    return exprs


# ═══════════════════════════════════════════════════════════════════════
# Inversion (PUSH_FILTER for strong-negative hs300)
# ═══════════════════════════════════════════════════════════════════════


def get_inversion_candidates(db_path: str) -> list[dict]:
    """hs300 P3 strong-negative factors (rank_ic < -0.02)."""
    with open_db(db_path, mode="ro") as conn:
        rows = conn.execute("""
            SELECT id, expression, rank_ic, ic_ir, sharpe
            FROM alpha_zoo
            WHERE stock_pool = 'hs300' AND metric_path = 'full' AND rank_ic < -0.02
            ORDER BY rank_ic ASC
        """).fetchall()
    return [dict(r) for r in rows]


def _negate_expression(expr: str) -> str:
    """Wrap an expression with -1 * to flip the sign."""
    expr = expr.strip()
    if expr.startswith("-"):
        return expr[1:].lstrip()
    return f"-1 * ({expr})"


# ═══════════════════════════════════════════════════════════════════════
# Daily push helpers
# ═══════════════════════════════════════════════════════════════════════


def max_lookback(expr: str) -> int:
    candidates = [int(x) for x in re.findall(r'\b(\d+)\b', str(expr)) if 2 <= int(x) <= 250]
    return max(candidates) if candidates else 5


def _fetch_uploadable_factors(client, status_filter: str | None = None) -> list[dict]:
    factors: list[dict] = []
    offset = 0
    while True:
        resp = client._request("get", f"/api/v1/factors?limit={FACTOR_PAGE_LIMIT}&offset={offset}")
        if not resp.ok:
            break
        payload = resp.json()
        page = payload.get("factors", [])
        if not page:
            break
        for f in page:
            status = (f.get("status") or "").lower()
            if status_filter and status != status_filter:
                continue
            if status in _ACCEPTS_UPLOAD:
                factors.append(f)
        if len(page) < FACTOR_PAGE_LIMIT:
            break
        offset += FACTOR_PAGE_LIMIT
    return factors


# ═══════════════════════════════════════════════════════════════════════
# Service class
# ═══════════════════════════════════════════════════════════════════════


class PushService:
    """Cloud-push facade.

    Methods:
        top(db_path, top_n, stock_pool, min_ir, min_calibrated_ic, dry_run)
            → push highest |rank_ic| factors
        inverted(db_path, dry_run)
            → push strong-negative hs300 with -1 * negation
        daily(as_of, universe, status, all_dates, dry_run)
            → refresh daily cross-sectional values for uploadable factors
    """

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or "alpha_zoo.db"

    @staticmethod
    def _resolve_api_key() -> str:
        api_key = os.environ.get("QUANTGPT_CLOUD_API_KEY", "")
        if not api_key:
            raise RuntimeError("QUANTGPT_CLOUD_API_KEY env var is required")
        return api_key

    def top(
        self,
        db_path: str | None = None,
        top_n: int = 10,
        stock_pool: str | None = None,
        min_ir: float = 0.0,
        min_calibrated_ic: float = 0.0,
        dry_run: bool = False,
    ) -> list[dict]:
        """Push the top-N factors by rank_ic."""
        from qsearch.infra.cloud_client import CloudClient

        db = db_path or self.db_path
        if not os.path.exists(db):
            raise FileNotFoundError(f"alpha_zoo.db not found: {db}")

        logger.info("=" * 60)
        logger.info("Push Top Factors → QuantGPT Cloud")
        logger.info("  Top N:  %d", top_n)
        logger.info("  Pool:   %s", stock_pool or "all")
        logger.info("  Min IR: %.2f", min_ir)
        logger.info("  Min Cal IC: %.3f", min_calibrated_ic)
        logger.info("  Dry run: %s", dry_run)
        logger.info("=" * 60)

        factors = query_top_factors(
            db, top_n, stock_pool=stock_pool,
            min_ir=min_ir, min_calibrated_ic=min_calibrated_ic,
        )
        if not factors:
            logger.error("No factors found!")
            return []

        for i, f in enumerate(factors, 1):
            logger.info("--- Factor %d/%d: rank_ic=%.4f ---", i, len(factors), f["rank_ic"])
            compute_universe = f["cloud_universe"]
            f["values"] = compute_factor_values(f["expression"], compute_universe)
            if f["values"] is None:
                f["error"] = "computation_failed"
            else:
                f["data_days"] = len(f["values"])
                logger.info("  ✅ Computed %d days", f["data_days"])

        if dry_run:
            logger.info("\n[DRY RUN] Skipping cloud upload. Here's what would be sent:")
            for i, f in enumerate(factors, 1):
                status = f"✅ {f['data_days']}d" if "data_days" in f else f"❌ {f.get('error', '?')}"
                logger.info("  %2d. [%s] %s...", i, status, f["expression"][:60])
            return factors

        api_key = self._resolve_api_key()
        client = CloudClient(api_key=api_key)
        existing_exprs = get_existing_cloud_expressions(client)
        if existing_exprs:
            logger.info("  Cloud has %d existing factors — will skip duplicates", len(existing_exprs))

        results: list[dict] = []
        for i, f in enumerate(factors, 1):
            logger.info("--- Factor %d/%d: %s... ---", i, len(factors), f["expression"][:50])
            if f["expression"] in existing_exprs:
                logger.info("  ⏭ Already on cloud, skipping")
                results.append({"status": "skipped", "reason": "already_exists"})
                continue
            if "error" in f:
                logger.warning("  ⚠ Skipping: %s", f["error"])
                results.append({"status": "skipped", "reason": f["error"]})
                continue
            if f.get("data_days", 0) < MIN_TRADING_DAYS:
                logger.warning("  ⚠ Only %d days (< %d), skipping submit",
                               f.get("data_days", 0), MIN_TRADING_DAYS)
                results.append({"status": "skipped", "reason": "insufficient_data"})
                continue
            time.sleep(0.5)
            validation = upload_factor(client, f, f["values"])
            results.append(validation)

            if validation:
                status = validation.get("status", "?")
                if status == "rejected":
                    _del = sqlite3.connect(db)
                    _del.execute("DELETE FROM alpha_zoo WHERE id=?", (f["id"],))
                    _del.execute("DELETE FROM subtree_index WHERE entry_id=?", (f["id"],))
                    _del.commit()
                    _del.close()
                    logger.info("  → %s — 已从本地删除", status.upper())
                else:
                    logger.info("  → %s", status.upper())
            else:
                logger.error("  → FAILED")
        return results

    def inverted(self, db_path: str | None = None, dry_run: bool = False) -> list[dict]:
        """Push hs300 P3 strong-negative factors with -1 * inversion."""
        from qsearch.infra.cloud_client import CloudClient

        db = db_path or self.db_path
        if not os.path.exists(db):
            raise FileNotFoundError(f"alpha_zoo.db not found: {db}")

        candidates = get_inversion_candidates(db)
        logger.info("Found %d strong-negative hs300 candidates to invert", len(candidates))
        if dry_run:
            for c in candidates:
                logger.info("  rank_ic=%.4f  %s", c["rank_ic"], c["expression"][:60])
            return candidates

        api_key = self._resolve_api_key()
        client = CloudClient(api_key=api_key)
        logger.info("Fetching existing cloud factors for dedup...")
        resp = client._request("get", "/api/v1/factors?limit=100")
        existing: set[str] = set()
        if resp.ok:
            existing = {f.get("expression", "") for f in resp.json().get("factors", [])}

        results: list[dict] = []
        for cand in candidates:
            expr_neg = _negate_expression(cand["expression"])
            if expr_neg in existing:
                logger.info("  ⏭ Negated expression already on cloud, skipping")
                results.append({"status": "skipped", "reason": "already_exists"})
                continue
            data = compute_factor_values(expr_neg, "hs300")
            if not data:
                results.append({"status": "skipped", "reason": "computation_failed"})
                continue
            f = {
                "id": cand["id"] + "_inv",
                "expression": expr_neg,
                "stock_pool": "hs300",
                "cloud_universe": "hs300",
                "rank_ic": -cand["rank_ic"],
                "ic_ir": cand.get("ic_ir", 0),
            }
            time.sleep(0.5)
            validation = upload_factor(client, f, data)
            results.append(validation or {"status": "failed"})
        return results

    def daily(
        self,
        as_of: date | None = None,
        universe: str | None = None,
        status: str | None = None,
        all_dates: bool = False,
        dry_run: bool = False,
    ) -> dict:
        """Refresh daily cross-sectional values for uploadable factors."""
        from qsearch.infra.cloud_client import CloudClient

        as_of = as_of or date.today()
        api_key = self._resolve_api_key()
        client = CloudClient(api_key=api_key)
        factors = _fetch_uploadable_factors(client, status_filter=status)
        logger.info("Found %d uploadable factors (status filter: %s)", len(factors), status or "any")

        # Group by universe to fetch market data once
        by_universe: dict[str, list[dict]] = defaultdict(list)
        for f in factors:
            u = f.get("universe") or "hs300"
            if universe and u != universe:
                continue
            by_universe[u].append(f)

        results = {"uploaded": 0, "skipped": 0, "failed": 0}
        for u, fs in by_universe.items():
            try:
                from qsearch.data.market import MarketDataFetcher, get_universe
                from qsearch.lib.expression import parse_expression
                from qsearch.data.fundamentals import detect_fundamental_vars, enrich_market_data
                from qsearch.services.offline.backtest import api_context

                with api_context():
                    fetcher = MarketDataFetcher()
                    stocks = get_universe(u)
                    if not stocks:
                        logger.warning("Empty universe: %s", u)
                        results["skipped"] += len(fs)
                        continue
                    lookback = max(max_lookback(f.get("expression", "")) for f in fs) + SAFETY_BUFFER_DAYS
                    start = (as_of - timedelta(days=lookback)).isoformat()
                    df = fetcher.fetch_stocks(stocks, start, as_of.isoformat())
                    if df is None or df.empty:
                        logger.warning("No market data for %s", u)
                        results["skipped"] += len(fs)
                        continue
                    for f in fs:
                        try:
                            expr = f.get("expression", "")
                            fund_vars = detect_fundamental_vars(expr)
                            if fund_vars:
                                df_e = enrich_market_data(df, fund_vars, stocks, start, as_of.isoformat())
                            else:
                                df_e = df
                            factor_fn = parse_expression(expr)
                            df_e = df_e.copy()
                            df_e["factor_value"] = factor_fn(df_e)
                            day_df = df_e[df_e["trade_date"] == pd.Timestamp(as_of)]
                            day_df = day_df.dropna(subset=["factor_value"])
                            values = {row["stock_code"]: round(float(row["factor_value"]), 6)
                                      for _, row in day_df.iterrows()
                                      if np.isfinite(row["factor_value"])}
                            if not values:
                                results["skipped"] += 1
                                continue
                            payload = [{"date": as_of.isoformat(), "values": values}]
                            converted = _convert_batch(payload)
                            if not dry_run:
                                client.upload_values(f["id"], converted)
                            results["uploaded"] += 1
                        except Exception as e:
                            logger.warning("Failed %s: %s", f.get("id", "?")[:8], e)
                            results["failed"] += 1
            except Exception as e:
                logger.error("Universe %s failed: %s", u, e)
                results["failed"] += len(fs)
        return results


# ═══════════════════════════════════════════════════════════════════════
# CLI entry points
# ═══════════════════════════════════════════════════════════════════════


def cli_main_top(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv; load_dotenv()  # noqa: E702
    parser = argparse.ArgumentParser(description="Push top factors to QuantGPT Cloud")
    parser.add_argument("--db", default="alpha_zoo.db")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--pool", default=None, choices=["hs300", "csi500", "all_a"])
    parser.add_argument("--min-ir", type=float, default=0.0)
    parser.add_argument("--min-calibrated-ic", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    svc = PushService(db_path=args.db)
    try:
        svc.top(
            top_n=args.top, stock_pool=args.pool,
            min_ir=args.min_ir, min_calibrated_ic=args.min_calibrated_ic,
            dry_run=args.dry_run,
        )
        return 0
    except FileNotFoundError as e:
        logger.error(str(e))
        return 1


def cli_main_inverted(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv; load_dotenv()  # noqa: E402
    parser = argparse.ArgumentParser(description="Push inverted hs300 P3 factors")
    parser.add_argument("--db", default="alpha_zoo.db")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    svc = PushService(db_path=args.db)
    try:
        svc.inverted(dry_run=args.dry_run)
        return 0
    except FileNotFoundError as e:
        logger.error(str(e))
        return 1


def cli_main_daily(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv; load_dotenv()  # noqa: E402
    import pandas as pd  # local import: only the daily path needs it
    parser = argparse.ArgumentParser(description="Daily push of factor values")
    parser.add_argument("--date", default=None, help="As-of date (YYYY-MM-DD)")
    parser.add_argument("--universe", default=None)
    parser.add_argument("--status", default=None, choices=["draft", "ready", "rejected"])
    parser.add_argument("--all-dates", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--show-exprs", action="store_true")
    args = parser.parse_args(argv)

    api_key = os.environ.get("QUANTGPT_CLOUD_API_KEY", "")
    if not api_key:
        logger.error("QUANTGPT_CLOUD_API_KEY env var is required")
        return 1
    as_of = datetime.strptime(args.date, "%Y-%m-%d").date() if args.date else date.today()

    if args.show_exprs:
        from qsearch.infra.cloud_client import CloudClient
        client = CloudClient(api_key=api_key)
        factors = _fetch_uploadable_factors(client, status_filter=args.status)
        for f in factors:
            print(f"  {f.get('id', '?')[:12]}  {f.get('universe', '?')}  {f.get('expression', '')[:80]}")
        return 0

    svc = PushService()
    result = svc.daily(
        as_of=as_of, universe=args.universe, status=args.status,
        all_dates=args.all_dates, dry_run=args.dry_run,
    )
    logger.info("Daily push result: %s", result)
    return 0
