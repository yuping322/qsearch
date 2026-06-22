"""Industry-level factor signal computation for sector rotation analysis."""

import json
import logging
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qsearch.lib.expression import parse_expression
from qsearch.lib._neutralize_core import (
    cap_neutralize,
    industry_neutralize,
)
from qsearch.lib._utils import (
    json_default,
    safe_apply_factor,
    sanitize_for_json,
    strip_outer_rank,
)

logger = logging.getLogger(__name__)


# Project root for cache directory
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_bs_lock = threading.Lock()


_INDUSTRY_SHORT_NAMES = {
    "C39计算机、通信和其他电子设备制造业": "电子",
    "J66货币金融服务": "银行",
    "C38电气机械和器材制造业": "电力设备",
    "J67资本市场服务": "券商",
    "C27医药制造业": "医药",
    "C26化学原料和化学制品制造业": "化工",
    "C35专用设备制造业": "机械",
    "C15酒、饮料和精制茶制造业": "食品饮料",
    "I65软件和信息技术服务业": "计算机",
    "C36汽车制造业": "汽车",
    "D44电力、热力生产和供应业": "公用事业",
    "E48土木工程建筑业": "建筑",
    "C32有色金属冶炼和压延加工业": "有色金属",
    "C30非金属矿物制品业": "建材",
    "K70房地产业": "房地产",
    "J68保险业": "保险",
    "C37铁路、船舶、航空航天和其他运输设备制造业": "军工",
    "G56航空运输业": "航空",
    "B06煤炭开采和洗选业": "煤炭",
    "I64互联网和相关服务": "互联网",
    "I63电信、广播电视和卫星传输服务": "通信",
    "C13农副食品加工业": "农业",
    "B09有色金属矿采选业": "矿业",
    "C31黑色金属冶炼和压延加工业": "钢铁",
    "C29橡胶和塑料制品业": "化纤",
    "C28化学纤维制造业": "纺织",
    "M73研究和试验发展": "科研",
    "Q84卫生": "医疗",
    "C34通用设备制造业": "通用设备",
    "B07石油和天然气开采业": "石油",
    "G54道路运输业": "交运",
    "R86广播、电视、电影和录音制作业": "传媒",
    "C14食品制造业": "食品",
    "C33金属制品业": "金属制品",
    "N77生态保护和环境治理业": "环保",
    "F51批发业": "商贸",
    "F52零售业": "零售",
    "L72商务服务业": "商务服务",
    "G55水上运输业": "航运",
}


def _shorten_industry_name(name: str) -> str:
    """Convert verbose CSRC industry name to short display name."""
    return _INDUSTRY_SHORT_NAMES.get(name, name)



def neutralize_factor(
    factor_values: pd.Series,
    market_df: pd.DataFrame,
    industry: bool = False,
    market_cap: bool = False,
) -> pd.Series:
    """Apply neutralization to factor values.

    Deprecated: use ``qsearch.lib.neutralize()`` instead, which accepts
    explicit column names rather than relying on market_df structure.

    Args:
        factor_values: Factor values (same index as market_df).
        market_df: Market data DataFrame.
        industry: Whether to apply industry neutralization.
        market_cap: Whether to apply market-cap neutralization.

    Returns:
        Neutralized factor values.
    """
    if not industry and not market_cap:
        return factor_values

    work = market_df[["trade_date", "stock_code"]].copy()
    work["factor_value"] = factor_values.values

    if industry:
        ind_data = get_industry_data(market_df["stock_code"].unique().tolist())
        if ind_data is not None and len(ind_data) > 0:
            work = work.merge(ind_data[["stock_code", "industry"]], on="stock_code", how="left")
            work["industry"] = work["industry"].fillna("其他")
            work["factor_value"] = industry_neutralize(work).values
            work = work.drop(columns=["industry"])
        else:
            logger.warning("Industry data not available, skipping industry neutralization")

    if market_cap:
        if "total_mv" in market_df.columns:
            work["market_cap"] = market_df["total_mv"].values
        elif "circ_mv" in market_df.columns:
            work["market_cap"] = market_df["circ_mv"].values
        else:
            shares_col = market_df["shares"].values if "shares" in market_df.columns else np.ones(len(market_df))
            work["market_cap"] = market_df["close"].values * shares_col
        work["factor_value"] = cap_neutralize(work).values
        work = work.drop(columns=["market_cap"])

    return pd.Series(work["factor_value"].values, index=factor_values.index)


def get_industry_data(stock_codes: list, as_of_date: str | None = None) -> pd.DataFrame | None:
    """Get industry classification for stocks from baostock.

    Uses Shenwan Level-1 industry classification. Caches per month.

    Args:
        stock_codes: 股票代码列表
        as_of_date: 截止日期 (YYYY-MM-DD). 如果提供, 使用该日期的行业分类快照.
                    这是前视偏差修复 — 默认使用当前月快照.

    Note: This function calls an external API (baostock) and therefore
    violates the lib/ "zero business dependencies" contract. It will be
    migrated to ``qsearch.data`` in a future refactor.

    Note on as_of_date: baostock query_stock_industry 返回的是当前行业分类,
    不是历史分类. as_of_date 仅在缓存键上区分 (不同月份缓存不同快照),
    真正的历史行业分类修复需要接入 CSRC/Shenwan 历史快照数据.
    """
    cache_dir = _PROJECT_ROOT / "data" / "industry"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Use as_of_date month as cache key (Fix: industry lookahead)
    if as_of_date is not None:
        ref_date = pd.Timestamp(as_of_date)
        month_key = ref_date.strftime("%Y-%m")
    else:
        month_key = time.strftime("%Y-%m")
    cache_path = cache_dir / f"industry_{month_key}.parquet"

    if cache_path.exists():
        try:
            df = pd.read_parquet(cache_path)
            if len(df) > 100:
                return df
        except Exception as e:
            logger.warning(f"[Neutralize] parquet 缓存读取失败: {e}")
            pass

    # Fetch from baostock
    try:
        import baostock as bs
    except ImportError:
        logger.warning("baostock not installed, cannot fetch industry data")
        return None

    results = []
    with _bs_lock:
        try:
            lg = bs.login()
            if lg.error_code != "0":
                return None

            for code in stock_codes:
                try:
                    rs = bs.query_stock_industry(code=code)
                    while rs.error_code == "0" and rs.next():
                        row = rs.get_row_data()
                        if len(row) >= 4:
                            results.append({
                                "stock_code": row[1],
                                "industry": row[3],  # industry name
                                "industry_code": row[2] if len(row) > 2 else "",
                            })
                        break
                except Exception as e:
                    logger.warning(f"[Neutralize] baostock 获取行业数据失败: {e}")
                    continue
        finally:
            try:
                bs.logout()
            except Exception as e:
                logger.warning(f"[Neutralize] baostock 注销失败: {e}")

    if not results:
        return None

    df = pd.DataFrame(results)
    try:
        df.to_parquet(cache_path, index=False)
    except Exception as e:
        logger.warning(f"[Neutralize] parquet 缓存写入失败: {e}")
        pass

    logger.info(f"Fetched industry data for {len(df)} stocks")
    return df
def compute_industry_signals(
    market_df: pd.DataFrame,
    templates: list,
) -> list[dict]:
    """Compute per-industry factor signals for sector rotation analysis.

    For each factor template, computes the industry-level mean of raw factor
    values on the latest trading day, then ranks industries across all factors
    to produce a composite score.

    Returns a list of dicts sorted by composite_score descending, each with:
        industry, stock_count, composite_score, direction, factor_details, top_factors
    """
    # get_industry_data is defined in this module now

    market_df = market_df.copy()
    market_df["trade_date"] = pd.to_datetime(market_df["trade_date"])
    market_df = market_df.sort_values(["stock_code", "trade_date"])

    all_dates = sorted(market_df["trade_date"].unique())
    if len(all_dates) < 2:
        return []

    today = all_dates[-1]
    yesterday = all_dates[-2]

    # Get industry classification
    stock_codes = market_df["stock_code"].unique().tolist()
    ind_data = get_industry_data(stock_codes)
    if ind_data is None or len(ind_data) == 0:
        logger.warning("[industry_signals] No industry data available")
        return []

    # Merge industry into market_df
    market_df = market_df.merge(
        ind_data[["stock_code", "industry"]], on="stock_code", how="left"
    )
    market_df["industry"] = market_df["industry"].fillna("其他")

    # Compute per-industry factor means for today and yesterday
    industry_records: dict[str, dict] = {}  # industry -> {factor_details, ...}

    for tmpl in templates:
        try:
            expr = tmpl["expression"]
            raw_expr = strip_outer_rank(expr)
            factor_func = parse_expression(raw_expr)
            market_df["_fv"] = safe_apply_factor(market_df, factor_func)

            for day_label, day_date in [("today", today), ("yesterday", yesterday)]:
                day_df = market_df.loc[
                    market_df["trade_date"] == day_date,
                    ["stock_code", "industry", "_fv"],
                ].dropna(subset=["_fv"])

                if len(day_df) < 10:
                    continue

                ind_means = day_df.groupby("industry")["_fv"].mean()
                for ind_name, mean_val in ind_means.items():
                    if ind_name not in industry_records:
                        industry_records[ind_name] = {
                            "factor_details": {},
                            "stock_count": 0,
                        }
                    fid = tmpl["id"]
                    if fid not in industry_records[ind_name]["factor_details"]:
                        industry_records[ind_name]["factor_details"][fid] = {
                            "name": tmpl["name"],
                        }
                    industry_records[ind_name]["factor_details"][fid][
                        f"{day_label}_mean"
                    ] = round(float(mean_val), 6)

            # Count stocks per industry (today only)
            today_df = market_df.loc[
                market_df["trade_date"] == today,
                ["stock_code", "industry"],
            ]
            for ind_name, cnt in today_df.groupby("industry").size().items():
                if ind_name in industry_records:
                    industry_records[ind_name]["stock_count"] = int(cnt)

        except Exception as e:
            logger.warning(f"[industry_signals] Factor {tmpl['id']} failed: {e}")

    if "_fv" in market_df.columns:
        market_df.drop(columns=["_fv"], inplace=True)

    if not industry_records:
        return []

    # Rank industries per factor and compute composite score
    # For each factor, rank industries by today_mean (higher = stronger)
    factor_ids = list({
        fid
        for rec in industry_records.values()
        for fid in rec["factor_details"]
    })
    industries = list(industry_records.keys())

    # Build matrix: rows=industries, cols=factors, values=today_mean
    for fid in factor_ids:
        vals = {}
        for ind in industries:
            fd = industry_records[ind]["factor_details"].get(fid, {})
            vals[ind] = fd.get("today_mean", np.nan)

        # Rank across industries (percentile rank 0-1)
        series = pd.Series(vals)
        ranked = series.rank(pct=True, na_option="keep")
        for ind in industries:
            fd = industry_records[ind]["factor_details"].get(fid)
            if fd:
                fd["rank"] = round(float(ranked.get(ind, 0.5)), 3)

    # Composite score: average rank across all factors, scaled to [-2, +2]
    results = []
    for ind in industries:
        rec = industry_records[ind]
        if rec["stock_count"] < 3:
            continue  # skip tiny industries

        ranks = [
            fd["rank"]
            for fd in rec["factor_details"].values()
            if "rank" in fd and not np.isnan(fd["rank"])
        ]
        if not ranks:
            continue

        avg_rank = float(np.mean(ranks))
        # Scale: 0.5 = neutral, map to [-2, +2]
        composite = round((avg_rank - 0.5) * 4, 2)

        # Direction
        if composite > 0.2:
            direction = "偏强"
        elif composite < -0.2:
            direction = "偏弱"
        else:
            direction = "中性"

        # Top factors: sort by rank, pick top 3 most extreme
        factor_list = []
        for fid, fd in rec["factor_details"].items():
            if "rank" not in fd:
                continue
            deviation = fd["rank"] - 0.5
            today_val = fd.get("today_mean", 0)
            yest_val = fd.get("yesterday_mean", 0)
            # BUG-R16-03 (2026-06-08): the previous
            # ``change = today_val - yest_val if yest_val else 0``
            # collapsed BOTH "no data" and "yesterday mean is exactly
            # zero" to 0. The 0-meal case (rare but possible for a
            # centred factor) would silently be reported as no
            # change. Use an explicit ``is None`` / NaN check so the
            # numeric-zero case flows through as a real delta.
            if yest_val is None or (isinstance(yest_val, float) and np.isnan(yest_val)):
                change = 0.0
            else:
                change = today_val - yest_val
            factor_list.append({
                "id": fid,
                "name": fd["name"],
                "rank": fd["rank"],
                "deviation": round(deviation, 3),
                "today_mean": today_val,
                "change": round(change, 6),
            })
        factor_list.sort(key=lambda x: abs(x["deviation"]), reverse=True)
        top_factors = factor_list[:3]

        results.append({
            "industry": _shorten_industry_name(ind),
            "stock_count": rec["stock_count"],
            "composite_score": composite,
            "direction": direction,
            "top_factors": top_factors,
            "factor_details": {
                fid: {
                    "name": fd["name"],
                    "rank": fd.get("rank", 0.5),
                    "today_mean": fd.get("today_mean", 0),
                    "yesterday_mean": fd.get("yesterday_mean", 0),
                }
                for fid, fd in rec["factor_details"].items()
            },
        })

    results.sort(key=lambda x: x["composite_score"], reverse=True)
    logger.info(
        f"[industry_signals] Computed signals for {len(results)} industries"
    )
    return sanitize_for_json(results)
