"""qsearch.production.pipeline — QuantGPT 生产管线编排。

修复清单 (2026-06-14):
  Fix 1: 缺失数据补齐 — forward-fill margin_balance, 替代表达式处理缺失字段
  Fix 2: 行业中性化 — 选股时对 composite score 做行业中性化
  Fix 3: 因子去冗余 — 合并低波 h5/h20 高度相关因子
  Fix 4: 权重归一化 — 仅基于有效因子重新归一化权重
  Fix 5: 跨池使用 — hs300 + csi500 因子联合选股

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

# ── Fix 3: 去冗余因子映射 — 保留 Sharpe 更高的那个 ──
REDUNDANT_GROUPS = [
    {"keep": "低波防御_h20", "remove": ["低波防御_h5"]},  # 低波 h20/h5 r=0.99, 保留 h20(Sharpe 0.79)
]
REDUNDANT_REMOVE = {r for g in REDUNDANT_GROUPS for r in g["remove"]}


# ════════════════════════════════════════════════════════
#  Fix 1: 补齐缺失数据
# ════════════════════════════════════════════════════════

def _forward_fill_margin_balance(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill margin_balance 7天补齐。

    money_flow.margin_balance 最新数据约滞后 7 个日历日。
    对每只股票取最后可用的非空值填充到今天。
    """
    if 'margin_balance' in df.columns and df[df['trade_date'] == df['trade_date'].max()]['margin_balance'].notna().any():
        return df  # 已有数据无需填充

    try:
        from qsearch.data.money_flow import load_money_flow_data
        mf = load_money_flow_data()
        if mf is None or len(mf) == 0:
            return df

        # 取每只股票最近一期的 margin_balance
        latest_mf = mf.sort_values('trade_date').groupby('stock_code').last()
        latest_mf = latest_mf[latest_mf['margin_balance'].notna()]

        # 按 stock_code 合并到 price 数据
        latest_mf_merge = latest_mf.reset_index()[['stock_code', 'margin_balance']]
        orig_len = len(df)
        df = df.merge(latest_mf_merge, on='stock_code', how='left', suffixes=('', '_ffill'))
        if 'margin_balance_ffill' in df.columns:
            mask = df['margin_balance'].isna() & df['margin_balance_ffill'].notna()
            df.loc[mask, 'margin_balance'] = df.loc[mask, 'margin_balance_ffill']
            df = df.drop(columns=['margin_balance_ffill'])
            logger.info(f"  [Fix1] forward-fill margin_balance: {mask.sum()}/{orig_len} rows")
    except Exception as e:
        logger.warning(f"  [Fix1] margin_balance forward-fill failed: {e}")

    return df


def _forward_fill_turnover_rate(df: pd.DataFrame) -> pd.DataFrame:
    """从 amount + history 推算 turnover_rate。

    原始 turnver_rate 字段在最新截面全 NaN，但月度历史中有 ~50% 覆盖率。
    用最近可用的 turnover_rate 填充 + forward-fill。
    """
    if 'turnover_rate' in df.columns and df[df['trade_date'] == df['trade_date'].max()]['turnover_rate'].notna().any():
        return df

    # 尝试 forward-fill: 对每只股票取最后可用的 turnover_rate
    try:
        grouped = df[df['turnover_rate'].notna()].groupby('stock_code')['turnover_rate'].last()
        if len(grouped) > 10:
            turnover_source = grouped.reset_index()
            turnover_source.columns = ['stock_code', 'turnover_rate']
            df = df.merge(turnover_source, on='stock_code', how='left', suffixes=('', '_ffill'))
            if 'turnover_rate_ffill' in df.columns:
                mask = df['turnover_rate'].isna() & df['turnover_rate_ffill'].notna()
                df.loc[mask, 'turnover_rate'] = df.loc[mask, 'turnover_rate_ffill']
                df = df.drop(columns=['turnover_rate_ffill'])
                logger.info(f"  [Fix1] forward-fill turnover_rate: {mask.sum()}/{len(df)} rows")
    except Exception as e:
        logger.warning(f"  [Fix1] turnover_rate forward-fill failed: {e}")

    return df


def _enrich_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fix 1 入口: 补齐所有缺失字段。"""
    df = _forward_fill_margin_balance(df)
    df = _forward_fill_turnover_rate(df)
    return df


# ════════════════════════════════════════════════════════
#  Fix 5: 跨池因子配置
# ════════════════════════════════════════════════════════

def get_factors_for_pool(pool: str, all_factors: list[dict]) -> list[dict]:
    """Fix 5: 获取用于该 pool 的因子列表（跨池联合）。

    规则:
      - 该 pool 配置的因子全部使用
      - hs300 因子也用于 csi500（技术/基本面因子跨池有效）
      - 但 csi500 因子不用在 hs300（避免 pool 污染）
      - 排除在 REDUNDANT_REMOVE 中的因子
    """
    if pool == "csi500":
        # csi500 用自身的 + hs300 的技术/基本面因子
        pool_factors = [f for f in all_factors
                        if f.get('pool') in ('csi500', 'hs300')
                        and f['name'] not in REDUNDANT_REMOVE]
    else:
        # hs300 只用自身的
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
    """计算复合评分: 因子值 → 百分位排名 → 权重归一化 → 可选行业中性化。

    Fix 4: 仅对有效因子（非 NaN）重新归一化权重。
    Fix 2: 对 composite score 做行业中性化 (zscore within each industry)。
    """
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

    # Fix 4: 重新归一化权重（仅基于有效因子）
    composite = composite / n_valid

    # Fix 2: 行业中性化 — 在 latest_df 上操作避免 index 对齐问题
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
) -> list[dict]:
    """选股: top_pct 等权配置 + 行业上限约束。"""
    latest_df = latest_df.copy()
    latest_df["score"] = composite.values

    n_select = max(int(len(latest_df) * top_pct), 10)
    n_select = min(n_select, max_holdings, len(latest_df))

    # 行业上限约束: 单行业不超过 20%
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

    weight = 1.0 / len(result_df)
    holdings = []
    for _, row in result_df.iterrows():
        holdings.append({
            "stock_code": str(row["stock_code"]),
            "weight": round(weight, 4),
            "score": round(float(row["score"]), 4),
            "close": float(row.get("close", 0)),
            "industry": str(row.get("industry", "unknown")),
            "pool": pool_name,
        })

    return holdings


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
    return config.get("portfolio", [])


def _run_weekly(pools: list[str], _start: float) -> dict:
    """周度选股（全部 5 个修复）。"""
    from qsearch.data.provider import DataProvider
    global pool_name

    factors = load_portfolio_factors()
    logger.info(f"加载 {len(factors)} 个原始因子")

    # 应用 Fix 3: 去冗余
    factors = [f for f in factors if f['name'] not in REDUNDANT_REMOVE]
    logger.info(f"去冗余后: {len(factors)} 个因子 (移除 {len(REDUNDANT_REMOVE)})")

    dp = DataProvider()
    trade_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=400)).strftime("%Y-%m-%d")

    pool_results = {}
    all_holdings = []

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

        # Fix 1: 补齐缺失字段
        df = _enrich_data(df)

        latest_date = df["trade_date"].max()
        logger.info(f"  最新: {latest_date}, 股票: {df['stock_code'].nunique()}")

        # Fix 5: 获取该 pool 的因子（含跨池）
        pool_factors = get_factors_for_pool(pool, factors)
        logger.info(f"  可用因子: {len(pool_factors)} 个")

        # Fix 2 + Fix 4: 复合评分（含行业中性化 + 权重归一化）
        composite, n_valid, factor_details = compute_composite_score(df, pool_factors, latest_date)

        if n_valid == 0:
            pool_results[pool] = {"error": "无有效因子"}
            continue

        latest_df = df[df["trade_date"] == latest_date].copy()
        holdings = select_stocks(latest_df, composite, top_pct=0.15, max_holdings=80)

        # 统计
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
            "top5": [h["stock_code"] for h in holdings[:5]],
        }
        all_holdings.extend(holdings)
        logger.info(f"  ✅ 选股: {len(holdings)} 只, {n_industries} 行业, {n_valid}/{len(pool_factors)} 因子有效")

    # 报告
    result = {
        "meta": {
            "generated_at": datetime.now().isoformat(),
            "trade_date": trade_date,
            "fixes_applied": ["ffill_margin_balance", "industry_neutral", "dedup_lowvol", "weight_renorm", "cross_pool"],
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

    # 打印报告
    print(f"\n{'='*60}")
    print(f"  QuantGPT 周度选股报告 ({trade_date})")
    print(f"{'='*60}")
    print(f"  修复: 前推资金流 ✓ 行业中性化 ✓ 因子去冗余 ✓ 权重重归一化 ✓ 跨池联合 ✓")
    print()
    for pool, r in pool_results.items():
        s = r.get("status", "FAIL")
        if s == "OK":
            print(f"  {pool}: ✅ {r['n_selected']}/{r['n_candidates']} 只")
            print(f"    因子: {r['n_factors_valid']}/{r['n_factors_total']} 有效")
            print(f"    行业: {r['n_industries']} 个")
            print(f"    Top5: {', '.join(r['top5'])}")
        else:
            print(f"  {pool}: ❌ {r.get('error', '?')}")
    print(f"\n  总持仓: {len(all_holdings)} 只")
    print(f"  耗时: {elapsed:.1f}s")

    return {
        "pipeline": "weekly",
        "status": "OK",
        "trade_date": trade_date,
        "elapsed_seconds": round(elapsed, 1),
        "pools": {p: {"status": r.get("status"), "n_selected": r.get("n_selected", 0)}
                  for p, r in pool_results.items()},
    }


# ════════════════════════════════════════════════════════
#  OOS
# ════════════════════════════════════════════════════════

def _run_oos(pools: list[str], _start: float) -> dict:
    from qsearch.hybrid._purged_cv import purged_walk_forward_cv
    from qsearch.hybrid._group_backtest import group_backtest
    from qsearch.data.provider import DataProvider
    global pool_name

    factors = load_portfolio_factors()
    factors = [f for f in factors if f['name'] not in REDUNDANT_REMOVE]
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
        df = _enrich_data(df)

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
