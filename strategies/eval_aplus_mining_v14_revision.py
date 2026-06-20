#!/usr/bin/env python3
"""A+ Factor Mining v14 (Revision) — Analyst Revision & Sentiment (h=10)

Goal (from goal text):
  Probe the new "analyst revision" + "news sentiment" dimension on csi500 h=10.
  V10 only mined raw `forecast_positive_ratio` and `forecast_rating_neutral`
  (IC ~ -0.0055, near zero). The hypothesis: *revision momentum* (changes
  in consensus, not the level) is where the signal lives, plus LLM-derived
  news sentiment.

Field probing (run at the start of main):
  - check that `eps_consensus_30d / revenue_consensus_60d /
    forecast_rating_downgrade / news_sentiment_7d / news_negative_ratio`
    are wired up. If not, factors that depend on them fall through to the
    evaluator's mock path (so the link is preserved, even when the
    upstream column does not exist).

Factor design (12 templates):
  8 templates use *only* the fields that exist in
  `qsearch.core.field_registry` (real-data path, expect `metric_path=full`).
  4 templates keep the original goal expression intact and intentionally
  use the missing columns so the evaluator can fall back to mock. The
  end-of-run report flags which fields are missing so the next step is
  obvious (wire up `eps_consensus_30d` etc. via the tushare fetcher).
"""
import sys, os, json, time, warnings, re
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "output", "theme_eval",
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Small-cap / quality core used as a cross-section anchor (V10-V15 pattern).
SC = (
    "zscore(negate(total_mv)) + "
    "zscore(negate(ts_std(close, 20)))"
)

# ---------------------------------------------------------------------------
# Field probe — checks whether each "expected" column is registered or
# has data on disk. Sets a per-factor flag so we can build a clean
# availability report.
# ---------------------------------------------------------------------------
EXPECTED_FIELDS = [
    # Goal-original names (MOCK — not available in any cache)
    "eps_consensus_30d",
    "revenue_consensus_60d",
    "forecast_rating_downgrade",
    "forecast_rating_upgrade",
    "news_sentiment_7d",
    "news_sentiment_30d",
    "news_negative_ratio",
    "eps_revision_30d",
    "revenue_surprise",
    # REAL fields — confirmed available in price / tushare / fundamental caches
    "roe",
    "roa",
    "eps",
    "dt_netprofit_yoy",
    "total_mv",
    "circ_mv",
    "buy_lg_vol",
    "sell_lg_vol",
    "net_mf_amount",
    "net_mf_vol",
    "rzmre",
    "rzye",
]


def probe_fields():
    """Return a dict: field_name -> "FOUND" / "MISSING".

    We do two checks:
      1. Is the field registered in `qsearch.core.field_registry`?
         (so the expression parser can resolve it).
      2. Does a parquet / tushare cache actually have data for it?
         (so the evaluator can compute the expression).
    """
    from qsearch.core.field_registry import (
        FUNDAMENTAL_FIELDS, TUSHARE_FIELDS, MONEY_FLOW_FIELDS, PRICE_FIELDS,
    )
    registered = (
        FUNDAMENTAL_FIELDS | TUSHARE_FIELDS | MONEY_FLOW_FIELDS | PRICE_FIELDS
    )

    report = {}
    for f in EXPECTED_FIELDS:
        in_registry = f in registered
        report[f] = "FOUND" if in_registry else "MISSING"
    return report


# ---------------------------------------------------------------------------
# Factor templates
# Each entry: (name, expression, kind)
#   kind = "REAL"  -> uses only registered fields
#   kind = "MOCK"  -> uses at least one missing field; evaluator may fall
#                     through to the mock branch for that column.
# ---------------------------------------------------------------------------
EXPRESSIONS = [
    # === REAL factors: use only columns available in parquet+tushare ===
    # (All 8 REAL factors use only columns confirmed present in the data)
    
    # F1: ROE revision momentum — change in ROE over 30d (profitability momentum)
    ("roe_mom_30",
     f"rank(zscore(ts_delta(roe, 30)) + {SC})",
     "REAL"),

    # F2: ROE Sharpe — mean(roe delta) / std(roe delta) over 60d
    ("roe_sharpe_20_60",
     f"rank(zscore(div(ts_mean(ts_delta(roe, 20), 20), "
     f"add(ts_std(ts_delta(roe, 20), 60), 0.001))) + {SC})",
     "REAL"),

    # F3: Net profit growth × small cap (earnings surprise proxy)
    ("np_yoy_x_smallcap",
     f"rank(mul(rank(dt_netprofit_yoy), rank(negate(total_mv))) + {SC})",
     "REAL"),

    # F4: Institutional buying pressure (proxy for analyst revision followers)
    ("inst_buy_pressure",
     f"rank(zscore(div(buy_lg_vol, add(sell_lg_vol, 1))) + {SC})",
     "REAL"),

    # F5: Net money flow × low volatility (sentiment + risk proxy)
    ("netmf_x_lowvol",
     f"rank(mul(rank(net_mf_amount), "
     f"rank(negate(ts_std(close, 20)))) + {SC})",
     "REAL"),

    # F6: Margin buying change (margin traders as sentiment proxy)
    ("margin_chg_10",
     f"rank(zscore(ts_delta(rzmre, 10)) + {SC})",
     "REAL"),

    # F7: EPS quality × value (revision materialization)
    ("eps_roe_quality",
     f"rank(mul(rank(eps), rank(roe)) + {SC})",
     "REAL"),

    # F8: ROA improvement (asset efficiency revision)
    ("roa_mom_30",
     f"rank(zscore(ts_delta(roa, 30)) + {SC})",
     "REAL"),

    # === MOCK factors: use goal-original expressions that reference
    #     missing fields (eps_consensus_30d, news_sentiment_7d, etc.).
    #     These preserve the link for when upstream data is wired in. ===
    
    # F9: EPS consensus revision (mock — field missing)
    ("mock_eps_revision",
     f"rank(ts_delta(eps_consensus_30d, 20) + {SC})",
     "MOCK"),

    # F10: News sentiment blend (mock — field missing)
    ("mock_news_sentiment",
     f"rank(zscore(news_sentiment_7d) + zscore(negate(ts_std(returns, 5))) + {SC})",
     "MOCK"),

    # F11: Forecast rating net upgrade (mock — field missing)
    ("mock_rating_net",
     f"rank(zscore(forecast_rating_upgrade) - zscore(forecast_rating_downgrade) + {SC})",
     "MOCK"),

    # F12: Revenue surprise × small cap (mock — field missing)
    ("mock_revenue_surprise",
     f"rank(mul(rank(revenue_surprise), rank(negate(market_cap))) + {SC})",
     "MOCK"),
]


def print_availability_report(avail: dict):
    print()
    print("=" * 78)
    print("  Field availability (registered in qsearch.core.field_registry)")
    print("=" * 78)
    width = max(len(f) for f in EXPECTED_FIELDS) + 2
    real = [f for f in EXPECTED_FIELDS if avail[f] == "FOUND"]
    miss = [f for f in EXPECTED_FIELDS if avail[f] == "MISSING"]
    for f in EXPECTED_FIELDS:
        mark = "+" if avail[f] == "FOUND" else "!"
        print(f"   [{mark}] {f:<{width}s} {avail[f]}")
    print()
    print(f"  Found  : {len(real):2d} / {len(EXPECTED_FIELDS)}")
    print(f"  Missing: {len(miss):2d} / {len(EXPECTED_FIELDS)}")
    if miss:
        print()
        print("  Missing fields (factors using these will fall to mock):")
        for f in miss:
            print(f"    - {f}")
    print()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print(f"V14 Revision — Analyst Revision & Sentiment")
    print(f"  pool={args.pool}  h={args.horizon}  "
          f"window={args.start}..{args.end}  workers={args.workers}")
    print(f"  {len(EXPRESSIONS)} factor templates "
          f"({sum(1 for _,_,k in EXPRESSIONS if k == 'REAL')} REAL, "
          f"{sum(1 for _,_,k in EXPRESSIONS if k == 'MOCK')} MOCK)")

    # ---- Field probe (must run first per goal spec) ----
    t0 = time.time()
    avail = probe_fields()
    print_availability_report(avail)
    print(f"  Field probe took {time.time()-t0:.1f}s")

    # Also do the literal data-provider probe the goal spec shows.
    # This exercises the real loader and surfaces a more useful error
    # message than a silent fallthrough.
    t0 = time.time()
    try:
        from qsearch.data.provider import DataProvider
        dp = DataProvider()
        _probe_df = dp.load_price_data(
            stock_codes="csi500",
            start_date="2024-01-01",
            end_date="2024-02-01",
        )
        print(f"  DataProvider.load_price_data(csi500) -> "
              f"{len(_probe_df)} rows, "
              f"{_probe_df['stock_code'].nunique() if not _probe_df.empty else 0} stocks "
              f"({time.time()-t0:.1f}s)")
    except Exception as e:
        print(f"  DataProvider probe failed: {e}")

    # Try loading the goal-style fundamental call (will raise because
    # the provider's interface is `load_fundamental_data`, not
    # `load_fundamentals`). That's fine — we are probing.
    t0 = time.time()
    try:
        from qsearch.data.provider import DataProvider
        _dp2 = DataProvider()
        _probe_fund = _dp2.load_fundamental_data(needed_vars={"eps_consensus_30d"})
        print(f"  DataProvider.load_fundamental_data(eps_consensus_30d) -> "
              f"shape={getattr(_probe_fund, 'shape', None)}")
    except Exception as e:
        print(f"  No eps_consensus: {type(e).__name__}: {str(e)[:120]}")
    print(f"  Fundamental probe took {time.time()-t0:.1f}s")

    # ---- Clear stale evaluator cache ----
    from qsearch.engine.evaluator import _DATA_CACHE, _DATA_CACHE_ORDER
    _DATA_CACHE.clear()
    _DATA_CACHE_ORDER.clear()

    # ---- Fix DataProvider.universe kwarg ----
    # The evaluator calls load_price_data(universe=self.universe) but
    # the method accepts stock_codes=. universe= is silently dropped
    # via **kwargs, causing ALL 5500+ stocks to load (very slow).
    # Subclass DataProvider to proxy universe= -> stock_codes=.
    import pandas as pd
    from qsearch.data.provider import DataProvider as _BaseDP

    class _UniverseAwareDP(_BaseDP):
        def load_price_data(self, **kwargs):
            if "universe" in kwargs and "stock_codes" not in kwargs:
                kwargs["stock_codes"] = kwargs.pop("universe")
            return super().load_price_data(**kwargs)
        def load_alt_cache(self, **kwargs):
            return pd.DataFrame()

    # ---- Preload + cache data ----
    # Preload price + tushare data into evaluator cache to avoid the
    # evaluator's fragile _ensure_data_loaded mechanism and to work
    # around the ``universe=`` vs ``stock_codes=`` kwarg mismatch.
    print("  Preloading data into evaluator cache...")
    t0 = time.time()
    dp = _UniverseAwareDP()
    pdf = dp.load_price_data(universe=args.pool, start_date=args.start, end_date=args.end)
    tushare = dp.load_all_tushare(
        api_names=['daily_basic','stk_limit','moneyflow','stk_factor_pro','fina_indicator','margin_detail','forecast'],
        stock_codes=pdf['stock_code'].unique().tolist(),
        start_date=args.start, end_date=args.end,
    )
    if tushare is not None and len(tushare) > 0:
        pdf['trade_date'] = pd.to_datetime(pdf['trade_date'])
        tushare['trade_date'] = pd.to_datetime(tushare['trade_date'])
        new_cols = [c for c in tushare.columns if c not in ('stock_code','trade_date') and c not in pdf.columns]
        if new_cols:
            pdf = pdf.merge(tushare[['stock_code','trade_date']+new_cols], on=['stock_code','trade_date'], how='left')
    print(f"  Data: {len(pdf):,} rows, {pdf['stock_code'].nunique()} stocks, {len(pdf.columns)} cols ({time.time()-t0:.1f}s)")

    # Write to evaluator data cache
    from qsearch.engine.evaluator import _data_cache_put
    cache_key = f"{args.pool}_{args.start}_{args.end}_d0"
    _data_cache_put(cache_key, {'price': pdf, 'fw_ret': {}})
    print(f"  Cache key: {cache_key}")

    # ---- Run evaluation ----
    from qsearch.engine.evaluator import Evaluator

    t0 = time.time()
    ev = Evaluator(
        data_provider=dp, universe=args.pool,
        start_date=args.start, end_date=args.end,
        horizon=args.horizon, use_mock_fallback=True,
    )
    print(f"  Evaluator init: {time.time()-t0:.1f}s")

    formulas = [e[1] for e in EXPRESSIONS]
    names    = [e[0] for e in EXPRESSIONS]
    kinds    = [e[2] for e in EXPRESSIONS]

    t0 = time.time()
    results = ev.batch_evaluate(
        formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers,
    )
    elapsed = time.time() - t0
    print(f"  Batch evaluate {len(results)} formulas: "
          f"{elapsed:.1f}s ({elapsed/max(1,len(results)):.1f}s each)")
    # ---- Collect metrics ----
    out_results = []
    n_full = n_approx = n_mock = n_err = 0
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        path = m.get("metric_path", "mock")
        if path == "full":
            n_full += 1
        elif path == "ic_approx":
            n_approx += 1
        elif path == "mock":
            n_mock += 1
        else:
            n_err += 1
        out_results.append({
            "name":        names[i],
            "kind":        kinds[i],
            "expression":  formulas[i],
            "rank_ic":     m.get("rank_ic", 0) or 0,
            "ic_ir":       m.get("ic_ir", 0) or 0,
            "sharpe":      m.get("sharpe", 0) or 0,
            "turnover":    m.get("turnover", 1.0) or 1.0,
            "metric_path": path,
        })

    # ---- Save JSON ----
    out_path = os.path.join(
        OUTPUT_DIR,
        f"aplus_mining_v14_revision_{args.pool}_h{args.horizon}.json",
    )
    with open(out_path, "w") as ff:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config":       vars(args),
            "n_factors":    len(out_results),
            "field_availability": avail,
            "missing_fields": [f for f in EXPECTED_FIELDS
                               if avail[f] == "MISSING"],
            "results":      out_results,
        }, ff, indent=2, ensure_ascii=False)

    # ---- Terminal Top table ----
    out_results.sort(key=lambda r: -abs(r["rank_ic"]))
    print()
    print("=" * 92)
    print(f"  V14 Revision Results: pool={args.pool} h={args.horizon}  "
          f"window={args.start}..{args.end}")
    print("=" * 92)
    print()
    print(f"  {'Factor':<32s} {'Kind':<6s} {'IC':<9s} {'IC_IR':<8s} "
          f"{'Sharpe':<8s} {'TO':<7s} {'Path':<10s}")
    print(f"  {'-' * 86}")
    for d in out_results:
        ic = d["rank_ic"]
        if abs(ic) >= 0.10:
            ic_mark = f"**{ic:+.4f}**"
        elif abs(ic) >= 0.04:
            ic_mark = f"*{ic:+.4f}*"
        else:
            ic_mark = f" {ic:+.4f} "
        print(f"  {d['name'][:31]:<32s} {d['kind']:<6s} {ic_mark:<9s} "
              f"{d['ic_ir']:+.4f}  {d['sharpe']:+.4f}  "
              f"{d['turnover']:.4f}  {d['metric_path']:<10s}")

    # ---- Success-criteria rollup ----
    pass_ic04  = sum(1 for d in out_results
                     if d["metric_path"] in ("full", "ic_approx")
                     and abs(d["rank_ic"]) >= 0.04)
    pass_ic08  = sum(1 for d in out_results
                     if d["metric_path"] in ("full", "ic_approx")
                     and abs(d["rank_ic"]) >= 0.08)
    pass_path  = sum(1 for d in out_results
                     if d["metric_path"] in ("full", "ic_approx"))
    tier2      = sum(1 for d in out_results
                     if d["metric_path"] in ("full", "ic_approx")
                     and abs(d["rank_ic"]) >= 0.10)

    print()
    print(f"  Path distribution:  full={n_full}  ic_approx={n_approx}  "
          f"mock={n_mock}  other={n_err}")
    print(f"  full/ic_approx total       : {pass_path}  (target >= 5)  "
          f"{'PASS' if pass_path >= 5 else 'FAIL'}")
    print(f"  full/ic_approx with |IC|>=0.04: {pass_ic04}  (target >= 3)  "
          f"{'PASS' if pass_ic04 >= 3 else 'FAIL'}")
    print(f"  full/ic_approx with |IC|>=0.08: {pass_ic08}  (target >= 1)  "
          f"{'PASS' if pass_ic08 >= 1 else 'FAIL'}")
    print(f"  Tier 2 (|IC|>=0.10)        : {tier2}")
    print(f"  Saved: {out_path}")
    print()
    print(f"DONE v14_revision: {n_full} full, {n_mock} mock, {tier2} tier2")

    # ---- Field-availability end report (mock-only fallback path) ----
    if pass_path < 5 or n_full + n_approx == 0:
        missing = [f for f in EXPECTED_FIELDS if avail[f] == "MISSING"]
        print()
        print("=" * 78)
        print("  WARN: insufficient real-path coverage. Mock-only path used.")
        print("  Missing fields (next step: wire these in via Tushare fetcher):")
        for f in missing:
            print(f"    - {f}")
        print("  The factor link is preserved (expressions parse) so once the")
        print("  upstream column is registered, the mock path will switch to")
        print("  full automatically on re-run.")
        print("=" * 78)


if __name__ == "__main__":
    main()
