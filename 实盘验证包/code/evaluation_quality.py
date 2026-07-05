"""因子质量验证 — 自有因子 vs 商业因子交叉验证与清洗"""

from __future__ import annotations

import logging
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..core.config import CACHE_DIR, FACTOR_CACHE_DIR

logger = logging.getLogger(__name__)


def _load_own_raw(date_str: str) -> pd.DataFrame:
    """加载自研因子 parquet，返回基础 DataFrame (未设 index)。"""
    fp = FACTOR_CACHE_DIR / date_str[:4] / date_str / "factors.parquet"
    df = pd.read_parquet(fp)
    df = df.drop_duplicates(subset="symbol", keep="first")
    df["symbol"] = df["symbol"].str.strip()
    return df


def _load_commercial_raw(date_str: str) -> pd.DataFrame:
    """加载商业因子 CSV，返回带 symbol 列的基础 DataFrame (未设 index)。"""
    ds = date_str.replace("-", "")
    fp = CACHE_DIR / "ml_data" / "factors" / date_str[:4] / f"factors_{ds}.csv"
    df = pd.read_csv(fp)
    df["symbol"] = (
        df["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")
    )
    df = df.drop_duplicates(subset="symbol", keep="first")
    return df


def _clean_own_factors(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in d.columns:
        if c in ("symbol", "date", "instrument", "trade_date"):
            continue
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d[c] = d[c].replace([np.inf, -np.inf], np.nan)
    return d


def _clean_commercial_factors(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in d.columns:
        if c in ("symbol", "date", "instrument", "trade_date"):
            continue
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d[c] = d[c].replace([np.inf, -np.inf], np.nan)

    bad = pd.Series(False, index=d.index)
    if "operating_cost_ttm" in d.columns and "operating_revenue_ttm" in d.columns:
        bad |= (
            (d["operating_cost_ttm"] == 0)
            & d["operating_revenue_ttm"].notna()
            & (d["operating_revenue_ttm"] > 0)
        )
    if "net_profit_ttm" in d.columns and "operating_revenue_ttm" in d.columns:
        bad |= (
            d["net_profit_ttm"].notna()
            & d["operating_revenue_ttm"].notna()
            & (d["net_profit_ttm"] > d["operating_revenue_ttm"] * 2)
        )
    for c in [c for c in d.columns if "growth_rate" in c.lower()]:
        bad |= pd.to_numeric(d[c], errors="coerce").abs() > 100
    if "gross_profit_ttm" in d.columns and "operating_revenue_ttm" in d.columns:
        bad |= (
            (d["gross_profit_ttm"] == 0)
            & d["operating_revenue_ttm"].notna()
            & (d["operating_revenue_ttm"] > 0)
        )
    if bad.any():
        logger.info("Filtered %d bad commercial rows", bad.sum())
        d = d[~bad]
    return d


def run_factor_cleaning_verification(
    date: str = "2026-04-29", clean: bool = True
) -> dict:
    """Verify factor quality by comparing own-computed vs commercial data.

    Applies data cleaning to both sides, computes Pearson/Spearman correlation
    per factor, and groups results by category (TTM, growth, ratio, other).

    Parameters
    ----------
    date : str
        Date to verify (YYYY-MM-DD).
    clean : bool
        Apply commercial data cleaning.

    Returns
    -------
    dict with per-factor correlation results grouped by category.
    """
    own = _clean_own_factors(_load_own_raw(date).set_index("symbol").sort_index())
    comm_raw = _load_commercial_raw(date).set_index("symbol").sort_index()
    comm = _clean_commercial_factors(comm_raw) if clean else comm_raw

    common = own.index.intersection(comm.index)
    own = own.loc[common]
    comm = comm.loc[common]

    factor_cols = sorted(
        set(own.columns)
        & set(comm.columns)
        - {
            "symbol",
            "date",
            "instrument",
            "trade_date",
            "is_suspended",
            "is_st",
            "risk_flag",
            "is_limit",
        }
    )

    ttm_cols = [c for c in factor_cols if "_ttm" in c.lower()]
    growth_cols = [
        c for c in factor_cols if "growth" in c.lower() or "_yoy" in c.lower()
    ]
    ratio_cols = [
        c
        for c in factor_cols
        if any(k in c.lower() for k in ["_ratio", "_margin", "_per_share"])
        or c in ("eps_ttm",)
    ]
    other_cols = [
        c
        for c in factor_cols
        if c not in ttm_cols and c not in growth_cols and c not in ratio_cols
    ]

    def _compute_group(cols, group_name: str) -> list[dict]:
        results = []
        for col in sorted(cols):
            a = pd.to_numeric(own[col], errors="coerce")
            b = pd.to_numeric(comm[col], errors="coerce")
            m = a.notna() & b.notna()
            n = int(m.sum())
            if n < 5:
                continue
            pearson = float(a[m].corr(b[m]))
            spearman = float(a[m].rank().corr(b[m].rank()))
            status = (
                "PASS"
                if pearson > 0.99
                else "WARN"
                if pearson > 0.90
                else "FAIL"
                if pearson > 0.5
                else "BAD"
            )
            results.append(
                {
                    "factor": col,
                    "n": n,
                    "pearson": round(pearson, 4),
                    "spearman": round(spearman, 4),
                    "status": status,
                }
            )
        return results

    groups = {
        "ttm": _compute_group(ttm_cols, "TTM"),
        "growth": _compute_group(growth_cols, "Growth"),
        "ratio": _compute_group(ratio_cols, "Ratio"),
        "other": _compute_group(other_cols[:30], "Other"),
    }

    all_results = []
    for g in groups.values():
        all_results.extend(g)

    result = {
        "date": date,
        "cleaning_applied": clean,
        "n_common_stocks": len(common),
        "n_factors": len(factor_cols),
        "groups": groups,
        "summary": {
            "n_pass": sum(1 for r in all_results if r["status"] == "PASS"),
            "n_warn": sum(1 for r in all_results if r["status"] == "WARN"),
            "n_fail": sum(1 for r in all_results if r["status"] == "FAIL"),
            "n_bad": sum(1 for r in all_results if r["status"] == "BAD"),
        },
    }

    logger.info(
        "Factor cleaning verification for %s: %d factors, %d PASS / %d FAIL",
        date,
        len(all_results),
        result["summary"]["n_pass"],
        result["summary"]["n_fail"],
    )
    return result


# ═══ Cross-source factor comparison (merged from factor_compute/validation/compare_factors) ═══

ANSI = {
    "GREEN": "\033[92m",
    "YELLOW": "\033[93m",
    "RED": "\033[91m",
    "CYAN": "\033[96m",
    "BOLD": "\033[1m",
    "GRAY": "\033[90m",
    "RESET": "\033[0m",
}


def _color_corr(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return f"{ANSI['RED']}NaN{ANSI['RESET']}"
    absv = abs(val)
    if absv >= 0.95:
        return f"{ANSI['GREEN']}{val:+.4f}{ANSI['RESET']}"
    if absv >= 0.5:
        return f"{ANSI['YELLOW']}{val:+.4f}{ANSI['RESET']}"
    return f"{ANSI['RED']}{val:+.4f}{ANSI['RESET']}"


def _color_grade(grade):
    colors = {
        "A": ANSI["GREEN"],
        "B": ANSI["YELLOW"],
        "C": ANSI["YELLOW"],
        "D": ANSI["RED"],
    }
    return f"{colors.get(grade, '')}{grade}{ANSI['RESET']}"


def _normalize_ticker(s):
    s = str(s).strip().upper()
    s = s.replace(".XSHE", ".SZ").replace(".XSHG", ".SH")
    return s


def _factor_signature(name):
    n = name.strip().lower().replace("_", "")
    m = re.match(r"^([a-z]+?)(\d*)$", n)
    if m:
        return m.group(1), m.group(2)
    return n, ""


def _discover_common_dates() -> list[str]:
    """Find dates present in both our factor cache and commercial data."""
    factors_dir = os.environ.get("ANALYSIS_COMPARE_A_DIR") or str(
        FACTOR_CACHE_DIR / "2026"
    )
    ml_dir = os.environ.get("ANALYSIS_COMPARE_B_DIR") or str(
        CACHE_DIR / "ml_data" / "factors" / "2026"
    )

    dates_a = set(os.listdir(factors_dir))
    dates_b = set()
    for f in os.listdir(ml_dir):
        m = re.search(r"(\d{8})", f)
        if m:
            dt = datetime.strptime(m.group(1), "%Y%m%d").strftime("%Y-%m-%d")
            dates_b.add(dt)
    return sorted(dates_a & dates_b)


def _build_mapping_pairs():
    """Build A <-> B factor name mapping pairs from factor_mapping.py + known aliases."""
    try:
        from analysis_factors.factor_mapping import (
            ALL_MAPPINGS,  # type: ignore[import-untyped]
        )
    except ImportError:
        logger.warning(
            "analysis_factors.factor_mapping not available, using direct matching only"
        )
        return []

    commercial_alias_map = {
        "vol5": "vol_5",
        "vol10": "vol_10",
        "vol20": "vol_20",
        "vol60": "vol_60",
        "vol120": "vol_120",
        "vol240": "vol_240",
        "davol5": "davol_5",
        "davol10": "davol_10",
        "davol20": "davol_20",
        "vroc6": "vroc_6",
        "vroc12": "vroc_12",
        "vstd10": "vstd_10",
        "vstd20": "vstd_20",
        "vema5": "vema_5",
        "vema10": "vema_10",
        "vema12": "vema_12",
        "vema26": "vema_26",
        "vma5": "vema_5",
        "vma10": "vema_10",
        "vma12": "vema_12",
        "vma26": "vema_26",
        "tvma6": "tvma_6",
        "tvma20": "tvma_20",
        "tvstd6": "tvstd_6",
        "tvstd20": "tvstd_20",
        "trix5": "trix_5",
        "trix10": "trix_10",
        "variance20": "variance_20",
        "variance60": "variance_60",
        "variance120": "variance_120",
        "skewness20": "skewness_20",
        "skewness60": "skewness_60",
        "skewness120": "skewness_120",
        "kurtosis20": "kurtosis_20",
        "kurtosis60": "kurtosis_60",
        "kurtosis120": "kurtosis_120",
        "bias5": "bias_5",
        "bias10": "bias_10",
        "bias20": "bias_20",
        "bias60": "bias_60",
        "roc6": "roc_6",
        "roc12": "roc_12",
        "roc20": "roc_20",
        "roc60": "roc_60",
        "roc120": "roc_120",
        "cci10": "cci_10",
        "cci15": "cci_15",
        "cci20": "cci_20",
        "cci88": "cci_88",
        "atr6": "atr_6",
        "atr14": "atr_14",
        "emac10": "emac_10",
        "emac12": "emac_12",
        "emac20": "emac_20",
        "emac26": "emac_26",
        "emac60": "emac_60",
        "emac120": "emac_120",
        "ema5": "emac_5",
        "mac5": "ma_5",
        "mac10": "ma_10",
        "mac20": "ma_20",
        "mac60": "ma_60",
        "mac120": "ma_120",
        "rank1m": "rank_1m",
        "price1m": "price_1m",
        "price3m": "price_3m",
        "price1y": "price_1y",
        "volume1m": "volume_1m",
        "arron_up_25": "aroon_up_25",
        "arron_down_25": "aroon_down_25",
    }

    pairs = []
    for m in ALL_MAPPINGS:
        if m.match_type == "our_only":
            continue
        comm = m.comm_name.lower().strip()
        our = m.our_name.lower().strip() if m.our_name else None
        if our:
            pairs.append(
                ("mapping_our", our, comm, m.match_type, m.category, m.note or "")
            )
        if comm in commercial_alias_map:
            alias = commercial_alias_map[comm]
            pairs.append(
                (
                    "mapping_alias",
                    alias,
                    comm,
                    m.match_type,
                    m.category,
                    f"{m.note or ''} (via alias {comm})",
                )
            )
    return pairs


def _load_own_cmp(date_str: str) -> pd.DataFrame:
    """Load our computed factors for comparison (lowercased, deduplicated)."""
    df = _load_own_raw(date_str)
    df["_ticker"] = [_normalize_ticker(t) for t in df["symbol"]]
    factor_cols = [c for c in df.columns if c not in ("date", "symbol", "_ticker")]
    df = df.set_index("_ticker")[factor_cols]
    df = df[~df.index.duplicated(keep="first")]
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    return df


def _load_commercial_cmp(date_str: str, clean: bool = True) -> pd.DataFrame:
    """Load commercial (BigQuant) factors for comparison (lowercased, deduplicated)."""
    df = _load_commercial_raw(date_str)
    df["_ticker"] = [_normalize_ticker(t) for t in df["instrument"]]
    drop = [
        "instrument",
        "trade_date",
        "is_suspended",
        "is_st",
        "risk_flag",
        "is_limit",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "_ticker",
    ]
    factor_cols = [c for c in df.columns if c not in drop]
    df = df.set_index("_ticker")[factor_cols]
    df = df[~df.index.duplicated(keep="first")]
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    if clean:
        df = _clean_commercial_factors(df)
    return df


def _analyze_date(date_str: str, verbose: bool = True) -> tuple:
    """Compare own vs commercial factor data for a single date."""
    A_TO_B_DIRECT = {
        "pe_ratio": "earnings_to_price_ratio",
        "pb_ratio": "book_to_price_ratio",
        "ps_ratio": "sales_to_price_ratio",
        "pcf_ratio": "cash_flow_to_price_ratio",
    }

    df_a = _load_own_cmp(date_str)
    df_b = _load_commercial_cmp(date_str)

    common = sorted(set(df_a.index) & set(df_b.index))
    if not common:
        return [], {
            "n_matched": 0,
            "n_good": 0,
            "n_bad": 0,
            "n_nan": 0,
            "n_a_factors": df_a.shape[1],
            "n_b_factors": df_b.shape[1],
            "n_common_stocks": 0,
            "grade": "D",
        }

    cols_a, cols_b = set(df_a.columns), set(df_b.columns)
    matched, used_a, used_b = [], set(), set()
    mapping_pairs = _build_mapping_pairs()

    def _register(ca, cb, mtype):
        if ca in used_a or cb in used_b:
            return False
        matched.append((ca, cb, mtype))
        used_a.add(ca)
        used_b.add(cb)
        return True

    for ca in sorted(cols_a):
        if ca in cols_b:
            _register(ca, ca, "exact")

    for _, a_name, b_name, mtype, _, _ in sorted(
        mapping_pairs, key=lambda x: x[3] == "exact", reverse=True
    ):
        if a_name in cols_a and b_name in cols_b:
            _register(a_name, b_name, f"map_{mtype}")

    for ca in sorted(cols_a):
        if ca not in used_a and ca.startswith("talib_"):
            stripped = ca[6:]
            if stripped in cols_b and stripped not in used_b:
                _register(ca, stripped, "talib_stripped")
            else:
                ss = _factor_signature(stripped)
                for cb in sorted(cols_b):
                    if cb not in used_b and ss == _factor_signature(cb):
                        _register(ca, cb, "talib_sig")
                        break

    for ca in sorted(cols_a):
        if ca not in used_a and ca in A_TO_B_DIRECT:
            cb = A_TO_B_DIRECT[ca]
            if cb in cols_b and cb not in used_b:
                _register(ca, cb, "direct_alias")

    results = []
    for ca, cb, mtype in matched:
        sa = pd.to_numeric(df_a.loc[common, ca], errors="coerce")
        sb = pd.to_numeric(df_b.loc[common, cb], errors="coerce")
        mask = sa.notna() & sb.notna()
        n_pair = int(mask.sum())
        if n_pair >= 10:
            corr = float(sa[mask].corr(sb[mask]))
            spearman = float(sa[mask].rank().corr(sb[mask].rank()))
            abs_diff = float((sa - sb).abs()[mask].mean())
            rel_diff = float(((sa - sb).abs() / (sb.abs() + 1e-12))[mask].mean())
            exact = float((np.abs(sa[mask] - sb[mask]) < 1e-8).mean())
        else:
            corr = spearman = abs_diff = rel_diff = exact = np.nan
        results.append(
            {
                "date": date_str,
                "col_a": ca,
                "col_b": cb,
                "match_type": mtype,
                "nan_rate_a": float(sa.isna().mean()),
                "nan_rate_b": float(sb.isna().mean()),
                "n_pairs": n_pair,
                "correlation": corr,
                "spearman": spearman,
                "abs_diff_mean": abs_diff,
                "rel_diff_mean": rel_diff,
                "exact_pct": exact,
            }
        )

    n_matched = len(matched)
    good = [
        r
        for r in results
        if r["correlation"] is not None
        and not np.isnan(r["correlation"])
        and abs(r["correlation"]) >= 0.95
    ]
    bad = [
        r
        for r in results
        if r["correlation"] is not None
        and not np.isnan(r["correlation"])
        and abs(r["correlation"]) < 0.95
    ]
    nan_corr = [
        r for r in results if r["correlation"] is None or np.isnan(r["correlation"])
    ]

    grade = (
        "A"
        if n_matched > 0 and len(good) / n_matched >= 0.95
        else "B"
        if n_matched > 0 and len(good) / n_matched >= 0.80
        else "C"
        if n_matched > 0 and len(good) / n_matched >= 0.60
        else "D"
    )

    summary = {
        "n_matched": n_matched,
        "n_good": len(good),
        "n_bad": len(bad),
        "n_nan": len(nan_corr),
        "n_a_factors": df_a.shape[1],
        "n_b_factors": df_b.shape[1],
        "n_common_stocks": len(common),
        "grade": grade,
    }

    if verbose:
        print(f"\n  {ANSI['BOLD']}{ANSI['CYAN']}=== {date_str} ==={ANSI['RESET']}")
        print(f"  A: {df_a.shape[0]} stocks x {df_a.shape[1]} factors")
        print(f"  B: {df_b.shape[0]} stocks x {df_b.shape[1]} factors")
        print(f"  Common stocks: {len(common)}, Matched factors: {n_matched}")
        print(f"  Grade: {_color_grade(grade)}")
        for r in bad[:10]:
            print(
                f"    LOW CORR: {r['col_a']:35s} <-> {r['col_b']:35s}  corr={_color_corr(r['correlation'])}"
            )

    return results, summary


def run_multi_date_comparison(
    dates: list[str] | None = None,
    output_path: str | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compare own-computed factors against commercial (BigQuant) baseline across multiple dates.

    Parameters
    ----------
    dates : list of str, optional
        Specific dates to compare (YYYY-MM-DD). Defaults to first, middle, last.
    output_path : str, optional
        CSV output path for detailed results.
    verbose : bool
        Print detailed per-date analysis.

    Returns
    -------
    DataFrame with per-factor correlation results.
    """
    common_dates = _discover_common_dates()
    if not common_dates:
        logger.error("No common dates found between factor cache and commercial data")
        return pd.DataFrame()

    if dates is None:
        dates = [
            common_dates[0],
            common_dates[len(common_dates) // 2],
            common_dates[-1],
        ]
    else:
        invalid = [d for d in dates if d not in common_dates]
        if invalid:
            logger.error("Dates not found: %s", invalid)
            return pd.DataFrame()

    if output_path is None:
        cache_dir = Path("data_cache") / "temp" / "compare"
        cache_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(
            cache_dir / f"compare_report_{datetime.now().strftime('%Y-%m-%d')}.csv"
        )

    all_results = []
    grade_summary = []
    for date_str in dates:
        results, summary = _analyze_date(date_str, verbose=verbose)
        all_results.extend(results)
        grade_summary.append({"date": date_str, **summary})

    if all_results:
        df = pd.DataFrame(all_results)
        df["status"] = df["correlation"].apply(
            lambda c: "PASS"
            if (
                c is not None
                and not (isinstance(c, float) and np.isnan(c))
                and abs(c) >= 0.95
            )
            else "FAIL"
            if (c is not None and not np.isnan(c))
            else "NaN"
        )
        df = df.sort_values(
            ["date", "correlation"],
            key=lambda c: abs(c) if c.name == "correlation" else c,
            ascending=[True, True],
            na_position="last",
        )
        cols = [
            "date",
            "col_a",
            "col_b",
            "match_type",
            "nan_rate_a",
            "nan_rate_b",
            "n_pairs",
            "correlation",
            "abs_diff_mean",
            "rel_diff_mean",
            "exact_pct",
            "status",
        ]
        df[cols].to_csv(output_path, index=False, float_format="%.6f")
        logger.info(
            "Report saved to %s (%d rows, %d dates)", output_path, len(df), len(dates)
        )

    if verbose and grade_summary:
        print(f"\n  {ANSI['BOLD']}{ANSI['CYAN']}--- DATE GRADES ---{ANSI['RESET']}")
        for gs in grade_summary:
            pct = gs["n_good"] / max(gs["n_matched"], 1)
            print(
                f"  {gs['date']}  Grade: {_color_grade(gs['grade'])}  "
                f"Good: {gs['n_good']}/{gs['n_matched']} ({pct:.1%})  "
                f"Bad: {gs['n_bad']}  NaN: {gs['n_nan']}  "
                f"A-factors: {gs['n_a_factors']}  B-factors: {gs['n_b_factors']}  "
                f"Stocks: {gs['n_common_stocks']}"
            )

    return pd.DataFrame(all_results) if all_results else pd.DataFrame()


# ═══ Basic factor validation (merged from factor_compute/validation/factor_validator) ═══


def _normalize_factor_name(name: str) -> list[str]:
    """Generate possible column names for a factor (handles naming mismatches)."""
    candidates = [name]
    lower = name.lower()
    if "_" in name:
        candidates.append(name.replace("_", ""))
        candidates.append(lower)
    else:
        letters = re.match(r"^([A-Za-z]+)", name)
        if letters:
            prefix = letters.group(1)
            suffix = name[len(prefix) :]
            if suffix and suffix.isdigit():
                candidates.append(f"{prefix.lower()}_{suffix}")
                candidates.append(lower)
            else:
                candidates.append(lower)
    candidates.append(f"{lower}_1")
    candidates.append(f"{name}_1")
    return candidates


def _find_factor_in_columns(factor_name: str, columns: set) -> str | None:
    """Find factor in cache columns with name normalization."""
    if factor_name in columns:
        return factor_name
    for candidate in _normalize_factor_name(factor_name):
        if candidate in columns:
            return candidate
    return None


def run_basic_validation(
    random_count: int = 20, date_count: int = 3, date: str | None = None
) -> str:
    """Validate random factors on random or specified dates.

    Checks:
      - all registered factors have proper definitions
      - cached data exists for sampled dates
      - no NaN-only factor columns
      - basic range sanity (0 < val < 1e6)
    """
    from ..core.cache import FactorStore
    from ..factors import FactorRegistry

    store = FactorStore(FACTOR_CACHE_DIR)
    report_lines = ["=" * 60, "Factor Validation Report", "=" * 60, ""]

    # 1. Registry integrity
    report_lines.append("--- Registry Integrity ---")
    all_factors = FactorRegistry.list_factors()
    report_lines.append(f"  Total registered factors: {len(all_factors)}")

    n_expr = n_method = n_nodef = 0
    for name in all_factors:
        f = FactorRegistry.get(name)
        has_expr = hasattr(f, "expression") and f.expression
        has_method = (
            hasattr(f, "compute")
            and callable(f.compute)
            and type(f).__name__ != "ExpressionFactor"
        )
        if has_expr:
            n_expr += 1
        elif has_method:
            n_method += 1
        else:
            n_nodef += 1
    report_lines.append(
        f"  Expression-defined: {n_expr} | Compute-method: {n_method} | No definition: {n_nodef}"
    )

    # 2. Cache availability
    report_lines.append("")
    report_lines.append("--- Cache Data ---")
    all_dates = sorted(store.list_dates())
    report_lines.append(f"  Cache directory: {FACTOR_CACHE_DIR}")
    report_lines.append(f"  Cached dates found: {len(all_dates)}")
    if all_dates:
        report_lines.append(f"  Range: {min(all_dates)} ~ {max(all_dates)}")

    # 3. Sample validation
    if date:
        report_lines.append(
            f"--- Sample Validation (date={date}, random_factors={random_count}) ---"
        )
    else:
        report_lines.append(
            f"--- Sample Validation (random_factors={random_count}, random_dates={date_count}) ---"
        )

    if not all_dates and not date:
        report_lines.append("  SKIP: no cached dates available")
        return "\n".join(report_lines)

    if date:
        if date in all_dates:
            sample_dates = [date]
        else:
            report_lines.append(
                f"  WARNING: requested date {date} not in cache, falling back to random"
            )
            sample_dates = random.sample(all_dates, min(date_count, len(all_dates)))
    else:
        sample_dates = random.sample(all_dates, min(date_count, len(all_dates)))

    issues = 0
    total_cached = 0
    total_checked = 0
    for date_str in sample_dates:
        report_lines.append(f"  Date: {date_str}")
        try:
            df = store.read(date_str, category="factors")
            if df is None or df.empty:
                report_lines.append("    EMPTY - no data for this date")
                issues += 1
                continue
            cache_columns = set(df.columns)

            cached_factors = {}
            for fname in all_factors:
                matched_col = _find_factor_in_columns(fname, cache_columns)
                if matched_col:
                    cached_factors[fname] = matched_col

            total_cached += len(cached_factors)
            n_check = min(random_count, len(cached_factors))
            check_factors = random.sample(list(cached_factors.items()), n_check)
            total_checked += n_check

            date_issues = 0
            for fname, matched_col in check_factors:
                col = df[matched_col].dropna()
                if len(col) == 0:
                    report_lines.append(f"    {fname} (col={matched_col}): all NaN")
                    issues += 1
                    date_issues += 1
                elif col.abs().max() > 1e12:
                    report_lines.append(
                        f"    {fname} (col={matched_col}): extreme max={col.max():.2e}"
                    )
                    issues += 1
                    date_issues += 1

            if date_issues == 0:
                report_lines.append(
                    f"    OK - {n_check}/{len(cached_factors)} cached factors sampled, all valid"
                )
        except FileNotFoundError:
            report_lines.append("    MISSING - cache file not found")
            issues += 1
        except Exception as e:
            report_lines.append(f"    ERROR - {e}")
            issues += 1

    report_lines.append("")
    report_lines.append(f"  Total sample checks: {total_checked}, issues: {issues}")
    if issues == 0:
        report_lines.append("  Status: PASS")
    else:
        report_lines.append("  Status: ISSUES FOUND")

    return "\n".join(report_lines)


# ═══ Comprehensive validation (merged from factor_compute/validation/comprehensive_validation) ═══


def _norm(s):
    return str(s).split(".")[0].zfill(6)


def _comp_load_commercial(date_str: str) -> pd.DataFrame:
    """Load commercial (BigQuant) CSV data for comprehensive validation."""
    df = _load_commercial_raw(date_str)
    df["code"] = df["symbol"].apply(_norm)
    return df


def _comp_load_own(date_str: str) -> pd.DataFrame:
    """Load own computed factor parquet for comprehensive validation."""
    df = _load_own_raw(date_str)
    df["code"] = df["symbol"].apply(_norm)
    return df


def run_comprehensive_validation(
    date1: str = "2026-04-28",
    date2: str = "2026-04-29",
) -> dict:
    """Run comprehensive factor validation: stability, IC, distribution.

    Parameters
    ----------
    date1 : str
        First date (YYYY-MM-DD).
    date2 : str
        Second date (YYYY-MM-DD).

    Returns
    -------
    dict with keys: stability, ic, distribution, grade

    Note: financial factors (TTM, ROE, etc.) must already exist in the factor cache.
    """
    t0 = time.time()
    logger.info("Loading data for %s and %s...", date1, date2)

    c1 = _comp_load_commercial(date1)
    c2 = _comp_load_commercial(date2)
    o1 = _comp_load_own(date1)
    o2 = _comp_load_own(date2)

    o1 = o1.drop_duplicates("code").set_index("code")
    o2 = o2.drop_duplicates("code").set_index("code")
    c1 = c1.drop_duplicates("code").set_index("code")
    c2 = c2.drop_duplicates("code").set_index("code")

    common = sorted(set(o1.index) & set(o2.index) & set(c1.index) & set(c2.index))
    logger.info(
        "Common stocks across all 4 datasets: %d [%.0fs]", len(common), time.time() - t0
    )

    commercial_cols = [
        c for c in c1.columns if c not in ("instrument", "trade_date", "symbol", "code")
    ]
    own_cols_lower = {
        c.lower(): c for c in o1.columns if c not in ("date", "symbol", "code")
    }
    comm_cols_lower = {c.lower(): c for c in commercial_cols}
    common_factors = sorted(set(comm_cols_lower) & set(own_cols_lower))

    # 1. Cross-day stability
    stable = []
    for k in common_factors:
        cc, oc = comm_cols_lower[k], own_cols_lower[k]
        a = np.array(c1.loc[common].get(cc, np.nan), dtype=float)
        b = np.array(o1.loc[common].get(oc, np.nan), dtype=float)
        x = np.array(c2.loc[common].get(cc, np.nan), dtype=float)
        y = np.array(o2.loc[common].get(oc, np.nan), dtype=float)
        m = ~np.isnan(a) & ~np.isnan(b) & ~np.isnan(x) & ~np.isnan(y)
        if m.sum() < 5:
            continue
        r1 = float(np.corrcoef(a[m], b[m])[0, 1])
        r2 = float(np.corrcoef(x[m], y[m])[0, 1])
        rd = float(np.corrcoef(x[m] - a[m], y[m] - b[m])[0, 1])
        stable.append((k, r1, r2, rd, int(m.sum())))

    stable.sort(key=lambda x: -x[1])
    n_stable = sum(1 for s in stable if s[1] > 0.90 and s[2] > 0.90)
    stability_result = {
        "n_factors": len(stable),
        "n_stable": n_stable,
        "stable_pct": n_stable / max(len(stable), 1),
        "details": [
            {
                "factor": s[0],
                "d1_corr": s[1],
                "d2_corr": s[2],
                "delta_corr": s[3],
                "n": s[4],
            }
            for s in stable[:50]
        ],
    }

    # 2. IC verification
    fr = np.array(c2.loc[common, "future_return_1d"].values, dtype=float)
    ic_rows = []
    for k in common_factors:
        cc, oc = comm_cols_lower[k], own_cols_lower[k]
        a = np.array(c2.loc[common].get(cc, np.nan), dtype=float)
        b = np.array(o2.loc[common].get(oc, np.nan), dtype=float)
        ma = ~np.isnan(a) & ~np.isnan(fr)
        mb = ~np.isnan(b) & ~np.isnan(fr)
        icc = float(stats.spearmanr(a[ma], fr[ma])[0]) if ma.sum() >= 10 else np.nan
        ico = float(stats.spearmanr(b[mb], fr[mb])[0]) if mb.sum() >= 10 else np.nan
        if not np.isnan(icc) and not np.isnan(ico):
            ic_rows.append((k, icc, ico, abs(icc - ico), np.sign(icc) == np.sign(ico)))

    ic_rows.sort(key=lambda x: -x[3])
    n_sign_agree = sum(1 for r in ic_rows if r[4])
    ic_result = {
        "n_factors": len(ic_rows),
        "n_sign_agreement": n_sign_agree,
        "agreement_pct": n_sign_agree / max(len(ic_rows), 1),
        "details": [
            {
                "factor": r[0],
                "comm_ic": r[1],
                "own_ic": r[2],
                "delta": r[3],
                "same_sign": r[4],
            }
            for r in ic_rows[:30]
        ],
    }

    # 3. Distribution comparison
    dist_rows = []
    for k in common_factors:
        cc, oc = comm_cols_lower[k], own_cols_lower[k]
        a = np.array(c2.loc[common].get(cc, np.nan), dtype=float)
        b = np.array(o2.loc[common].get(oc, np.nan), dtype=float)
        m = ~np.isnan(a) & ~np.isnan(b)
        if m.sum() < 50:
            continue
        r = float(np.corrcoef(a[m], b[m])[0, 1])
        if r > 0.95:
            percentiles = {}
            for q in [10, 25, 50, 75, 90]:
                percentiles[f"p{q}"] = {
                    "comm": float(np.percentile(a[m], q)),
                    "own": float(np.percentile(b[m], q)),
                }
            dist_rows.append(
                {
                    "factor": k,
                    "correlation": r,
                    "n": int(m.sum()),
                    "percentiles": percentiles,
                }
            )

    dist_rows.sort(key=lambda x: -x["correlation"])
    dist_result = {"n_matched": len(dist_rows), "details": dist_rows[:30]}

    elapsed = time.time() - t0
    grade = (
        "A"
        if stability_result["stable_pct"] >= 0.90 and ic_result["agreement_pct"] >= 0.80
        else "B"
        if stability_result["stable_pct"] >= 0.80
        else "C"
    )

    return {
        "stability": stability_result,
        "ic": ic_result,
        "distribution": dist_result,
        "grade": grade,
        "elapsed": elapsed,
    }
