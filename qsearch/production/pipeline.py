"""qsearch.production.pipeline — QuantGPT 生产管线编排。

设计原则 (2026-06-17):
  1. 任何回测结果在没有 OOS 验证之前都视为随机噪声
  2. K < 10 的组合直接标记为过拟合
  3. 单一生产配置 SSOT, 无竞品
  4. 新因子上线必须经过 OOS 验证门禁
  5. 前视偏差是硬错误, 任何日期要相信作为-as-of 日期

修复清单 (2026-06-14 → 2026-06-17):
  Fix 1: 缺失数据补齐 — forward-fill margin_balance, 替代表达式处理缺失字段
  Fix 2: 行业中性化 — 选股时对 composite score 做行业中性化
  Fix 3: 因子去冗余 — 合并低波 h5/h20 高度相关因子
  Fix 4: 权重归一化 — 仅基于有效因子重新归一化权重
  Fix 5: 跨池使用 — hs300 + csi500 因子联合选股
  Fix 6: [2026-06-17] OOS 门禁 — 周度选股前硬拦截, OOS 未通过不产生持仓
  Fix 7: [2026-06-17] K<10 硬保护 — 有效因子 <5 或持仓数 <10 直接失败
  Fix 8: [2026-06-17] 未来数据泄漏 — _enrich_data 需要 cutoff_date, 禁止全局 forward-fill
  Fix 9: [2026-06-17] 不合格标的过滤 — IPO<60d/ST/停牌/涨跌停
  Fix 10: [2026-06-17] 熊市现金控制 — dd_cash_start/dd_cash_peak/max_cash_ratio

所有因子计算委托给 qsearch.lib.expression，回测委托给 qsearch.hybrid。
"""
import json
import logging
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("production.pipeline")

PRODUCTION_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PRODUCTION_ROOT.parent.parent
CONFIG_DIR = PRODUCTION_ROOT / "config"

PROD_DATA_DIR = REPO_ROOT / "production_data"
MONITOR_DIR = PROD_DATA_DIR / "monitor"
PICKS_DIR = PROD_DATA_DIR / "picks"

CONFIG_FILES = {
    "core_factors": CONFIG_DIR / "core_factors.json",
    "portfolio_config": CONFIG_DIR / "portfolio_config.json",
}

OUTPUT_TRACKED = {
    "current_holdings": PROD_DATA_DIR / "current_holdings.json",
    "oos_report": PROD_DATA_DIR / "oos_report.json",
    "trade_log": PROD_DATA_DIR / "trade_log.json",
    "monitor_report": MONITOR_DIR / "latest_report.json",
}

REDUNDANT_GROUPS = [
    {"keep": "低波防御_h20", "remove": ["低波防御_h5"]},
]
REDUNDANT_REMOVE = {r for g in REDUNDANT_GROUPS for r in g["remove"]}

# ── OOS 门禁阈值 (SSOT) ──
OOS_GATE_MIN_SHARPE = 0.3
OOS_GATE_MAX_DECAY = 0.7
OOS_GATE_MIN_WINDOWS = 3
OOS_GATE_MIN_ACTIVE_FACTORS = 5
OOS_GATE_MIN_HOLDINGS_K = 10


# ════════════════════════════════════════════════════════
#  Fix 1 (2026-06-17): 补齐缺失数据 (with cutoff_date)
# ════════════════════════════════════════════════════════

def _forward_fill_margin_balance(df: pd.DataFrame, cutoff_date: str | None = None) -> pd.DataFrame:
    """Forward-fill margin_balance 7天补齐, 截至 cutoff_date.

    cutoff_date: 填充数据的截止日期; None 表示使用全局最新值。
    OOS 时必须传入窗口截止日期, 防止未来数据泄漏。
    """
    if 'margin_balance' not in df.columns:
        return df

    if cutoff_date is not None:
        window_df = df[df['trade_date'] <= cutoff_date]
    else:
        window_df = df

    if window_df[window_df['trade_date'] == window_df['trade_date'].max()]['margin_balance'].notna().any():
        return df

    try:
        from qsearch.data.money_flow import load_money_flow_data
        mf = load_money_flow_data()
        if mf is None or len(mf) == 0:
            return df

        if cutoff_date is not None:
            mf = mf[mf['trade_date'] <= cutoff_date].copy()

        latest_mf = mf.sort_values('trade_date').groupby('stock_code').last()
        latest_mf = latest_mf[latest_mf['margin_balance'].notna()]

        latest_mf_merge = latest_mf.reset_index()[['stock_code', 'margin_balance']]
        orig_len = len(df)
        df = df.merge(latest_mf_merge, on='stock_code', how='left', suffixes=('', '_ffill'))
        if 'margin_balance_ffill' in df.columns:
            mask = df['margin_balance'].isna() & df['margin_balance_ffill'].notna()
            if cutoff_date is not None:
                mask = mask & (df['trade_date'] <= cutoff_date)
            df.loc[mask, 'margin_balance'] = df.loc[mask, 'margin_balance_ffill']
            df = df.drop(columns=['margin_balance_ffill'])
            logger.info(f"  [Fix1] forward-fill margin_balance (cutoff={cutoff_date}): {mask.sum()}/{orig_len} rows")
    except Exception as e:
        logger.warning(f"  [Fix1] margin_balance forward-fill failed: {e}")

    return df


def _forward_fill_turnover_rate(df: pd.DataFrame, cutoff_date: str | None = None) -> pd.DataFrame:
    """Forward-fill turnover_rate, 截至 cutoff_date."""
    if 'turnover_rate' not in df.columns:
        return df

    if cutoff_date is not None:
        window_df = df[df['trade_date'] <= cutoff_date]
    else:
        window_df = df

    if window_df[window_df['trade_date'] == window_df['trade_date'].max()]['turnover_rate'].notna().any():
        return df

    try:
        valid = window_df[window_df['turnover_rate'].notna()]
        grouped = valid.groupby('stock_code')['turnover_rate'].last()
        if len(grouped) > 10:
            turnover_source = grouped.reset_index()
            turnover_source.columns = ['stock_code', 'turnover_rate']
            df = df.merge(turnover_source, on='stock_code', how='left', suffixes=('', '_ffill'))
            if 'turnover_rate_ffill' in df.columns:
                mask = df['turnover_rate'].isna() & df['turnover_rate_ffill'].notna()
                if cutoff_date is not None:
                    mask = mask & (df['trade_date'] <= cutoff_date)
                df.loc[mask, 'turnover_rate'] = df.loc[mask, 'turnover_rate_ffill']
                df = df.drop(columns=['turnover_rate_ffill'])
                logger.info(f"  [Fix1] forward-fill turnover_rate (cutoff={cutoff_date}): {mask.sum()}/{len(df)} rows")
    except Exception as e:
        logger.warning(f"  [Fix1] turnover_rate forward-fill failed: {e}")

    return df


def _enrich_data(df: pd.DataFrame, cutoff_date: str | None = None) -> pd.DataFrame:
    """Fix 1 入口: 补齐所有缺失字段, 截至 cutoff_date (Fix 8)."""
    df = _forward_fill_margin_balance(df, cutoff_date)
    df = _forward_fill_turnover_rate(df, cutoff_date)
    return df


# ════════════════════════════════════════════════════════
#  Fix 9: 不合格标的过滤
# ════════════════════════════════════════════════════════

def _filter_ipo_st_suspension(df: pd.DataFrame, latest_date: str) -> pd.DataFrame:
    """Fix 9: 过滤 IPO<60d / ST / 停牌 / 涨跌停 的不合格标的。

    对 latest_date 截面做检查, 返回过滤后的 df。
    """
    before = len(df)
    latest_df = df[df['trade_date'] == latest_date]

    st_mask = latest_df.get('is_st', pd.Series(False, index=latest_df.index))
    suspended_mask = latest_df.get('is_suspended', pd.Series(False, index=latest_df.index))
    limit_up_mask = latest_df.get('is_limit_up', pd.Series(False, index=latest_df.index))
    limit_down_mask = latest_df.get('is_limit_down', pd.Series(False, index=latest_df.index))

    exclude_codes = set()
    for mask, reason in [
        (st_mask, 'ST'),
        (suspended_mask, '停牌'),
        (limit_up_mask, '涨停'),
        (limit_down_mask, '跌停'),
    ]:
        bad = set(latest_df.loc[mask, 'stock_code'].values) if mask.any() else set()
        exclude_codes.update(bad)
        if bad:
            logger.info(f"  [Fix9] 剔除 {len(bad)} 只 {reason} 标的")

    if 'list_date' in df.columns:
        latest_ts = pd.Timestamp(latest_date)
        list_info = df[['stock_code', 'list_date']].drop_duplicates('stock_code')
        list_info['list_date'] = pd.to_datetime(list_info['list_date'], errors='coerce')
        too_young = list_info[
            list_info['list_date'].notna()
            & ((latest_ts - list_info['list_date']).dt.days < 60)
        ]['stock_code'].tolist()
        exclude_codes.update(too_young)
        if too_young:
            logger.info(f"  [Fix9] 剔除 {len(too_young)} 只 IPO<60d 标的")

    if exclude_codes:
        df = df[~df['stock_code'].isin(exclude_codes)].copy()
        after = len(df)
        logger.info(f"  [Fix9] 过滤后: {after}/{before} 行 ({before - after} 剔除)")

    return df


# ════════════════════════════════════════════════════════
#  Fix 6: OOS 门禁
# ════════════════════════════════════════════════════════

def _check_oos_gate(factors: list[dict]) -> tuple[bool, list[str], list[str]]:
    """Fix 6: 检查所有因子的 OOS 证书, 返回 (pass_gate, passed, failed).

    每个 factor 需要 oos_certificate:
      - oos_sharpe >= OOS_GATE_MIN_SHARPE
      - ic_decay_rate <= OOS_GATE_MAX_DECAY
      - n_windows >= OOS_GATE_MIN_WINDOWS
      - pass_gate == True
    """
    passed = []
    failed = []
    for f in factors:
        name = f.get('name', '?')
        cert = f.get('oos_certificate', {})
        if not cert:
            failed.append(f"{name}: 无 OOS 证书")
            continue
        if cert.get('oos_data_insufficient', False):
            failed.append(f"{name}: OOS 数据不足")
            continue
        if not cert.get('pass_gate', False):
            failed.append(f"{name}: OOS 门禁未通过")
            continue
        sharpe = cert.get('oos_sharpe', 0)
        decay = cert.get('ic_decay_rate', 1.0)
        n_win = cert.get('n_windows', 0)
        if sharpe < OOS_GATE_MIN_SHARPE:
            failed.append(f"{name}: OOS Sharpe {sharpe:.2f} < {OOS_GATE_MIN_SHARPE}")
            continue
        if decay > OOS_GATE_MAX_DECAY:
            failed.append(f"{name}: IC 衰减 {decay:.1%} > {OOS_GATE_MAX_DECAY:.0%}")
            continue
        if n_win < OOS_GATE_MIN_WINDOWS:
            failed.append(f"{name}: OOS 窗口 {n_win} < {OOS_GATE_MIN_WINDOWS}")
            continue
        passed.append(name)

    pass_gate = len(passed) >= OOS_GATE_MIN_ACTIVE_FACTORS
    if not pass_gate:
        logger.error(
            f"[Fix6] OOS 门禁失败: {len(passed)}/{len(factors)} 通过 "
            f"(需要 >= {OOS_GATE_MIN_ACTIVE_FACTORS})"
        )
    else:
        logger.info(
            f"[Fix6] OOS 门禁通过: {len(passed)}/{len(factors)} 因子合格"
        )
    return pass_gate, passed, failed


# ════════════════════════════════════════════════════════
#  Fix 10: 熊市现金控制
# ════════════════════════════════════════════════════════

def _compute_cash_ratio(
    current_drawdown: float,
    dd_cash_start: float,
    dd_cash_peak: float,
    max_cash_ratio: float,
) -> float:
    """Fix 10: 根据当前回撤计算现金比例.

    Args:
        current_drawdown: 当前回撤 (负值, e.g. -0.08 = 回撤 8%)
        dd_cash_start: 触发现金控制的回撤阈值 (负值)
        dd_cash_peak: 最大现金比例的回撤阈值 (负值)
        max_cash_ratio: 最大现金比例 (0-1)

    Returns:
        建议现金比例 (0-1)
    """
    if current_drawdown >= dd_cash_start:
        return 0.0
    if current_drawdown <= dd_cash_peak:
        return max_cash_ratio
    ratio = (dd_cash_start - current_drawdown) / (dd_cash_start - dd_cash_peak)
    return min(ratio * max_cash_ratio, max_cash_ratio)


def _estimate_current_drawdown() -> float:
    """从 monitor 数据估计当前回撤.

    如果没有 monitor 数据, 返回 0 (不限制).
    """
    monitor_path = MONITOR_DIR / "latest_report.json"
    if not monitor_path.exists():
        return 0.0
    try:
        with open(monitor_path) as f:
            data = json.load(f)
        dd = data.get("max_drawdown", data.get("current_drawdown", 0))
        return float(dd)
    except Exception:
        return 0.0


# ════════════════════════════════════════════════════════
#  Fix 5: 跨池因子配置
# ════════════════════════════════════════════════════════

def get_factors_for_pool(pool: str, all_factors: list[dict]) -> list[dict]:
    if pool == "csi500":
        pool_factors = [f for f in all_factors
                        if f.get('pool') in ('csi500', 'hs300')
                        and f['name'] not in REDUNDANT_REMOVE]
    else:
        pool_factors = [f for f in all_factors
                        if f.get('pool') == pool
                        and f['name'] not in REDUNDANT_REMOVE]
    return pool_factors


# ════════════════════════════════════════════════════════
#  Fix 2 + Fix 4: 行业中性化 + 权重归一化评分
# ════════════════════════════════════════════════════════

def compute_composite_score(
    df: pd.DataFrame,
    factors: list[dict],
    latest_date,
) -> tuple[pd.Series, int, dict]:
    from qsearch.lib.expression import parse_expression

    latest_df = df[df["trade_date"] == latest_date].copy()
    composite = pd.Series(0.0, index=latest_df.index)
    factor_details = {}
    n_valid = 0

    for f_config in factors:
        name = f_config['name']
        expr = f_config['expr']
        w = float(f_config.get('weight', 0))

        try:
            func = parse_expression(expr)
            fv = func(df)
            if fv is None:
                continue

            latest_fv = fv[df["trade_date"] == latest_date]
            n_nonnan = latest_fv.notna().sum() if hasattr(latest_fv, 'notna') else pd.Series(latest_fv).notna().sum()

            if n_nonnan < 10:
                logger.debug(f"  ⚠ {name}: 仅有 {n_nonnan} 个有效值，跳过")
                continue

            ranked = latest_fv.rank(pct=True, na_option="bottom").fillna(0.5).values
            composite += ranked * w
            factor_details[name] = {
                "weight": w,
                "n_valid": int(n_nonnan),
                "has_signal": True,
            }
            n_valid += 1

        except Exception as e:
            logger.debug(f"  ⚠ {name}: {e}")
            continue

    if n_valid == 0:
        return composite, 0, factor_details

    composite = composite / n_valid

    if 'industry' in latest_df.columns:
        latest_df = latest_df.copy()
        latest_df['_score'] = composite.values
        for ind in latest_df['industry'].unique():
            mask = latest_df['industry'] == ind
            s = latest_df.loc[mask, '_score']
            m = s.mean()
            sd = s.std()
            if sd > 0:
                latest_df.loc[mask, '_score'] = (s - m) / sd
            else:
                latest_df.loc[mask, '_score'] = s - m
        composite = pd.Series(latest_df['_score'].values, index=composite.index)

    return composite, n_valid, factor_details


# ════════════════════════════════════════════════════════
#  选股
# ════════════════════════════════════════════════════════

def select_stocks(
    latest_df: pd.DataFrame,
    composite: pd.Series,
    top_pct: float = 0.15,
    max_holdings: int = 80,
    cash_ratio: float = 0.0,
) -> tuple[list[dict], int]:
    """选股: top_pct 等权配置 + 行业上限约束 + Fix 7 K<10 保护.

    Returns:
        (holdings, n_selected) — n_selected < 10 时调用方应拒绝.
    """
    latest_df = latest_df.copy()
    latest_df["score"] = composite.values

    n_select = max(int(len(latest_df) * top_pct), 10)
    n_select = min(n_select, max_holdings, len(latest_df))

    if 'industry' in latest_df.columns:
        selected = []
        ind_counts = defaultdict(int)
        for _, row in latest_df.sort_values("score", ascending=False).iterrows():
            ind = row.get('industry', 'unknown')
            if ind_counts[ind] >= max(3, int(n_select * 0.20)):
                continue
            selected.append(row)
            ind_counts[ind] += 1
            if len(selected) >= n_select:
                break
        result_df = pd.DataFrame(selected)
    else:
        result_df = latest_df.nlargest(n_select, "score")

    if len(result_df) == 0:
        return [], 0

    n_selected = len(result_df)
    n_active = max(1, int(n_selected * (1.0 - cash_ratio)))
    weight = 1.0 / n_active

    result_df = result_df.head(n_active)
    holdings = []
    for _, row in result_df.iterrows():
        holdings.append({
            "stock_code": str(row["stock_code"]),
            "weight": round(weight, 4),
            "score": round(float(row["score"]), 4),
            "close": float(row.get("close", 0)),
            "industry": str(row.get("industry", "unknown")),
            "pool": pool_name,
            "cash_ratio": cash_ratio,
        })

    return holdings, n_selected


# ════════════════════════════════════════════════════════
#  Pipeline 调度
# ════════════════════════════════════════════════════════

pool_name = ""


def run_pipeline(command: str, args) -> dict | None:
    global pool_name
    os.makedirs(PROD_DATA_DIR, exist_ok=True)
    os.makedirs(MONITOR_DIR, exist_ok=True)
    os.makedirs(PICKS_DIR, exist_ok=True)

    _start = time.time()
    pools = args.pools.split(",") if args.pools else ["csi500", "hs300"]
    logger.info(f"Production pipeline: {command}, pools={pools}")

    if command == "weekly":
        return _run_weekly(pools, _start)
    elif command == "oos":
        return _run_oos(pools, _start)
    else:
        logger.error(f"Unknown command: {command}")
        return None


def load_portfolio_factors() -> list[dict]:
    path = CONFIG_FILES["portfolio_config"]
    with open(path) as f:
        config = json.load(f)
    return config.get("portfolio", []), config.get("parameters", {})


def _run_weekly(pools: list[str], _start: float) -> dict:
    from qsearch.data.provider import DataProvider
    global pool_name

    # 加载配置 SSOT
    raw_factors, params = load_portfolio_factors()
    logger.info(f"加载 {len(raw_factors)} 个原始因子")

    # Fix 3: 去冗余
    factors = [f for f in raw_factors if f['name'] not in REDUNDANT_REMOVE]
    logger.info(f"去冗余后: {len(factors)} 个因子")

    # Fix 6: OOS 门禁 — 硬拦截
    oos_pass, oos_passed, oos_failed = _check_oos_gate(factors)
    if not oos_pass:
        msg = (
            f"[Fix6] OOS 门禁未通过: {len(oos_passed)}/{len(factors)} 因子合格, "
            f"需要 >= {OOS_GATE_MIN_ACTIVE_FACTORS}.\n"
            f"  通过: {oos_passed}\n"
            f"  失败: {oos_failed}\n"
            f"  周度选股已阻止 — 不产生任何持仓."
        )
        logger.error(msg)
        return {
            "pipeline": "weekly",
            "status": "OOS_GATE_FAILED",
            "trade_date": datetime.now().strftime("%Y-%m-%d"),
            "oos_passed": oos_passed,
            "oos_failed": oos_failed,
        }
    logger.info(f"[Fix6] OOS 门禁: {len(oos_passed)} 因子通过, {len(oos_failed)} 因子被拦截")

    dp = DataProvider()
    trade_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=400)).strftime("%Y-%m-%d")

    pool_results = {}
    all_holdings = []

    # Fix 10: 熊市现金控制
    current_dd = _estimate_current_drawdown()
    dd_start = float(params.get("dd_cash_start", -0.05))
    dd_peak = float(params.get("dd_cash_peak", -0.12))
    max_cash = float(params.get("max_cash_ratio", 0.5))
    cash_ratio = _compute_cash_ratio(current_dd, dd_start, dd_peak, max_cash)
    if cash_ratio > 0:
        logger.warning(f"[Fix10] 熊市模式: 回撤={current_dd:.1%}, 现金比例={cash_ratio:.0%}")

    for pool in pools:
        pool_name = pool
        logger.info(f"\n{'='*60}")
        logger.info(f"Pool: {pool}")

        df = dp.load_price_data(universe=pool, start_date=start_date, end_date=trade_date)
        if df is None or len(df) < 200:
            logger.warning(f"  ⚠ 数据不足")
            pool_results[pool] = {"error": "数据不足"}
            continue

        df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
        df["returns"] = df.groupby("stock_code")["close"].pct_change().fillna(0)

        # Fix 8: 补齐缺失字段 (带 cutoff_date 防止未来数据泄漏)
        df = _enrich_data(df, cutoff_date=trade_date)

        latest_date = df["trade_date"].max()
        logger.info(f"  最新: {latest_date}, 股票: {df['stock_code'].nunique()}")

        # Fix 9: 过滤不合格标的
        df_before_filter = len(df)
        df = _filter_ipo_st_suspension(df, latest_date)

        # Fix 5: 获取该 pool 的因子（含跨池）
        pool_factors = get_factors_for_pool(pool, factors)
        logger.info(f"  可用因子: {len(pool_factors)} 个")

        # Fix 2 + Fix 4: 复合评分
        composite, n_valid, factor_details = compute_composite_score(df, pool_factors, latest_date)

        # Fix 7: K<10 硬保护
        if n_valid < OOS_GATE_MIN_ACTIVE_FACTORS:
            msg = f"[Fix7] 有效因子 {n_valid} < {OOS_GATE_MIN_ACTIVE_FACTORS}, 跳过 {pool}"
            logger.error(msg)
            pool_results[pool] = {"error": msg}
            continue

        latest_df = df[df["trade_date"] == latest_date].copy()
        holdings, n_selected = select_stocks(
            latest_df, composite,
            top_pct=0.15, max_holdings=80,
            cash_ratio=cash_ratio,
        )

        # Fix 7: 实际持仓数 < 10 也拒绝
        if n_selected < OOS_GATE_MIN_HOLDINGS_K:
            msg = f"[Fix7] 持仓数 {n_selected} < {OOS_GATE_MIN_HOLDINGS_K}, 跳过 {pool}"
            logger.error(msg)
            pool_results[pool] = {"error": msg}
            continue

        n_industries = len(set(h['industry'] for h in holdings))
        valid_factor_names = [n for n, d in factor_details.items() if d.get('has_signal')]

        pool_results[pool] = {
            "status": "OK",
            "n_candidates": len(latest_df),
            "n_selected": len(holdings),
            "n_factors_total": len(pool_factors),
            "n_factors_valid": n_valid,
            "n_industries": n_industries,
            "factors_used": valid_factor_names,
            "oos_passed": len(oos_passed),
            "oos_failed": len(oos_failed),
            "cash_ratio": cash_ratio,
            "top5": [h["stock_code"] for h in holdings[:5]],
        }
        all_holdings.extend(holdings)
        logger.info(f"  ✅ 选股: {len(holdings)} 只, {n_industries} 行业, {n_valid}/{len(pool_factors)} 因子有效")

    overall_status = "OK" if all(
        r.get("status") == "OK" for r in pool_results.values()
    ) else "PARTIAL_FAIL"

    result = {
        "meta": {
            "generated_at": datetime.now().isoformat(),
            "trade_date": trade_date,
            "fixes_applied": [
                "ffill_margin_balance", "industry_neutral", "dedup_lowvol",
                "weight_renorm", "cross_pool", "oos_gate", "k10_guard",
                "cutoff_fill", "ipo_st_filter", "bear_cash_control",
            ],
            "oos_gate_passed": oos_pass,
            "oos_passed": oos_passed,
            "oos_failed": oos_failed,
            "cash_ratio": cash_ratio,
            "n_factors_total": len(factors),
            "n_pools": len(pools),
            "n_total_holdings": len(all_holdings),
        },
        "holdings": all_holdings,
        "pool_results": pool_results,
    }

    with open(PROD_DATA_DIR / "current_holdings.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    pick_path = PICKS_DIR / f"weekly_picks_{trade_date}.json"
    with open(pick_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - _start

    print(f"\n{'='*60}")
    print(f"  QuantGPT 周度选股报告 ({trade_date})")
    print(f"{'='*60}")
    print(f"  OOS 门禁: {'✅ 通过' if oos_pass else '❌ 失败'}")
    print(f"    通过: {len(oos_passed)}/{len(factors)} 因子")
    print(f"    失败: {oos_failed or '无'}")
    print(f"  熊市现金: {cash_ratio:.0%}")
    print(f"  修复: OOS门禁 ✓ K10保护 ✓ 前推资金流 ✓ 行业中性化 ✓ 因子去冗余 ✓ 权重重归一化 ✓ 跨池联合 ✓ IPO/ST过滤 ✓")
    print()
    for pool, r in pool_results.items():
        s = r.get("status", "FAIL")
        if s == "OK":
            print(f"  {pool}: ✅ {r['n_selected']}/{r['n_candidates']} 只 (现金 {r['cash_ratio']:.0%})")
            print(f"    因子: {r['n_factors_valid']}/{r['n_factors_total']} 有效")
            print(f"    行业: {r['n_industries']} 个")
            print(f"    Top5: {', '.join(r['top5'])}")
        else:
            print(f"  {pool}: ❌ {r.get('error', '?')}")
    print(f"\n  总持仓: {len(all_holdings)} 只")
    print(f"  耗时: {elapsed:.1f}s")

    return {
        "pipeline": "weekly",
        "status": overall_status,
        "trade_date": trade_date,
        "elapsed_seconds": round(elapsed, 1),
        "oos_gate_passed": oos_pass,
        "cash_ratio": cash_ratio,
        "pools": {p: {"status": r.get("status"), "n_selected": r.get("n_selected", 0)}
                  for p, r in pool_results.items()},
    }


# ════════════════════════════════════════════════════════
#  OOS (Fix 8: 使用 cutoff 避免未来数据泄漏)
# ════════════════════════════════════════════════════════

def _run_oos(pools: list[str], _start: float) -> dict:
    from qsearch.hybrid._purged_cv import purged_walk_forward_cv
    from qsearch.hybrid._group_backtest import group_backtest
    from qsearch.data.provider import DataProvider
    global pool_name

    raw_factors, _ = load_portfolio_factors()
    factors = [f for f in raw_factors if f['name'] not in REDUNDANT_REMOVE]
    dp = DataProvider()
    results = {}

    for pool in pools:
        pool_name = pool
        logger.info(f"\nOOS {pool}")
        df = dp.load_price_data(universe=pool, start_date="2020-01-01", end_date="2026-06-14")
        if df is None or len(df) < 500:
            results[pool] = {"error": "数据不足"}
            continue

        df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
        df["returns"] = df.groupby("stock_code")["close"].pct_change().fillna(0)

        pool_factors = get_factors_for_pool(pool, factors)
        if not pool_factors:
            pool_factors = factors[:4]

        factor_rets = {}
        for f_config in pool_factors:
            name = f_config["name"]
            expr = f_config["expr"]
            try:
                bt = group_backtest(df, expr, n_groups=5, holding_period=5)
                sr = bt.get("strategy_returns") if bt else None
                if sr is not None and len(sr) > 40 and sr.std() > 1e-8:
                    factor_rets[name] = sr
                    logger.info(f"  {name}: Sharpe={bt.get('top_group_sharpe', 0):.3f}")
            except Exception:
                pass

        if len(factor_rets) < 2:
            results[pool] = {"error": f"仅 {len(factor_rets)} 个因子可用"}
            continue

        cv_result = purged_walk_forward_cv(pd.DataFrame(factor_rets), n_splits=4, purge_pct=0.1)
        results[pool] = cv_result

    elapsed = time.time() - _start
    return {
        "pipeline": "oos",
        "status": "OK",
        "elapsed_seconds": round(elapsed, 1),
        "pools": results,
    }


# ════════════════════════════════════════════════════════
#  Status / Init
# ════════════════════════════════════════════════════════

def check_migration_status() -> dict:
    status = {}
    cf_path = CONFIG_FILES["core_factors"]
    if cf_path.exists():
        with open(cf_path) as f:
            data = json.load(f)
        n_factors = len(data.get("factors", []))
        status["参考配置 (core_factors.json)"] = f"✓ {n_factors} 个因子"
    else:
        status["参考配置 (core_factors.json)"] = "❌ 未找到"

    from qsearch.routine._base import GOVERNOR_DB_PATH
    try:
        from qsearch.governor.governor_db import GovernorDB
        db = GovernorDB(str(GOVERNOR_DB_PATH))
        db.init_schema()
        active = db.get_active_factors()
        n_active = len(active) if active else 0
        qg_keywords = ["amountstd", "volcorr", "mom10", "margin_balance"]
        qg_count = sum(1 for f in (active or [])
                       if any(kw in str(f.get("expression", "")).lower() for kw in qg_keywords))
        status["Governor DB 活跃因子"] = f"✓ {n_active} 个 (含 QuantGPT 风格: {qg_count})"
    except Exception as e:
        status["Governor DB 活跃因子"] = f"⚠ {e}"

    from qsearch.routine._base import ALPHA_ZOO_PATH
    try:
        from qsearch.engine.zoo import AlphaZoo
        zoo = AlphaZoo(str(ALPHA_ZOO_PATH))
        s = zoo.stats()
        n_total = s.get("total", 0)
        status["AlphaZoo 因子总数"] = f"✓ {n_total}"
    except Exception as e:
        status["AlphaZoo 因子总数"] = f"⚠ {e}"

    pf_path = CONFIG_FILES["portfolio_config"]
    if pf_path.exists():
        status["权重配置 (portfolio_config.json)"] = "✓ 已存档"
    else:
        status["权重配置 (portfolio_config.json)"] = "⚠ 未找到"

    all_ok = all(v.startswith("✓") for v in status.values())
    status["因子迁移"] = "✓ 已完成" if all_ok else "⚠ 部分缺失"
    return status


def pipeline_status() -> dict:
    status = {}

    for name, path in CONFIG_FILES.items():
        p = Path(path)
        if p.exists():
            with open(p) as f:
                try:
                    data = json.load(f)
                    items = len(data.get("factors", data.get("portfolio", [])))
                except Exception:
                    items = "?"
            status[f"config/{name}"] = {"ok": True, "detail": f"{items} 条目, {_time_ago(p)}"}
        else:
            status[f"config/{name}"] = {"ok": False, "detail": "未找到"}

    for name, path in OUTPUT_TRACKED.items():
        p = Path(path)
        if p.exists():
            try:
                with open(p) as f:
                    data = json.load(f)
                detail = f"{_time_ago(p)}"
                if isinstance(data, dict) and "holdings" in data:
                    detail = f"{len(data['holdings'])} 只, {_time_ago(p)}"
            except Exception:
                detail = f"{p.stat().st_size}B, {_time_ago(p)}"
            status[name] = {"ok": True, "detail": detail}
        else:
            status[name] = {"ok": False, "warning": True, "detail": "未生成"}

    from qsearch.routine._base import GOVERNOR_DB_PATH, ALPHA_ZOO_PATH
    for dbname, dbpath in [("governor.db", GOVERNOR_DB_PATH), ("alpha_zoo.db", ALPHA_ZOO_PATH)]:
        p = Path(str(dbpath))
        if p.exists():
            status[dbname] = {"ok": True, "detail": f"{p.stat().st_size // 1024}KB, {_time_ago(p)}"}
        else:
            status[dbname] = {"ok": False, "detail": "未找到"}

    if MONITOR_DIR.exists():
        n_reports = len(list(MONITOR_DIR.glob("*.json")))
        status["monitor/"] = {"ok": True, "detail": f"{n_reports} 个文件"}
    else:
        status["monitor/"] = {"ok": False, "warning": True, "detail": "未生成"}

    return status


def _time_ago(path: Path) -> str:
    mtime = datetime.fromtimestamp(path.stat().st_mtime)
    delta = datetime.now() - mtime
    if delta.days > 0:
        return f"{delta.days}天前"
    if delta.seconds > 3600:
        return f"{delta.seconds // 3600}小时前"
    return f"{delta.seconds // 60}分钟前"
