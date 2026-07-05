#!/usr/bin/env python3
"""
因子计算引擎 — v5 清洁版

仅计算 F3 (20日低波动), 然后做行业中性化。
F7 和 F15 已被诊断报告确认为无效/有害, 不再计算。

数据依赖:
  - OHLCV日线: F3 (pct_change计算波动率)
  - 行业分类: 申万一级 (industry_2026-06.parquet)

行业中性化:
  使用 qsearch.lib._neutralize_core.industry_neutralize()
  method=demean: 减去行业均值 → 纯行业内低波选股
  method=zscore: 行业内z-score归一化
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import config
import sys, os


def _pct_to_decimal(pct_series: pd.Series) -> pd.Series:
    """将百分比pct_change转为小数 (如 +1.2 → 0.012)"""
    return pct_series / 100.0


def compute_f3(panel: pd.DataFrame) -> pd.Series:
    """F3: 20日低波动 = -ts_std(returns, 20)

    pct_change 是百分比 (如 +1.2 表示 +1.2%), 先除100转为小数。
    低波动股票获得较高得分 (负波动率, 绝对值小的得分高)。
    """
    ret = panel.groupby("stock_code")["pct_change"].transform(_pct_to_decimal)
    vol = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(20, min_periods=5).std()
    )
    return (-vol).fillna(0.0)


def compute_amount(panel: pd.DataFrame) -> pd.Series:
    """F1: 成交额倒序 = -amount_ma5

    amount 是当日成交额(元), 值越大流动性越好。
    低成交额股票有流动性溢价效应 (IC=-0.0455)。
    取5日移动均值后翻转符号, 低成交额得高分。
    """
    amt = panel.groupby("stock_code")["amount"].transform(
        lambda x: x.rolling(5, min_periods=2).mean()
    )
    return (-amt).fillna(0.0)


def compute_mom20(panel: pd.DataFrame) -> pd.Series:
    """F2: 20日动量倒序 = -cumret_20

    pct_change 是百分比, 先转小数再累积。
    A股反转效应大于动量效应 (IC=-0.0184)。
    翻转符号后, 近期跌幅大的股票得高分 (超跌反弹逻辑)。
    """
    ret = panel.groupby("stock_code")["pct_change"].transform(_pct_to_decimal)
    cumret = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(20, min_periods=5).apply(
            lambda y: np.prod(1 + y) - 1, raw=True
        )
    )
    return (-cumret).fillna(0.0)


def cross_sectional_zscore(series: pd.Series, group: pd.Series) -> pd.Series:
    """截面z-score归一化 (按交易日分组)"""
    return series.groupby(group).transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-10)
    )


def load_industry_map(data_dir: str) -> pd.DataFrame:
    """加载行业分类数据

    industry_2026-06.parquet 包含:
      stock_code (str), industry (str, 如 "SW48"), industry_code (str)
    """
    path = os.path.join(data_dir, "industry", "industry_2026-06.parquet")
    if not os.path.exists(path):
        print(f"  [industry] ⚠ 行业文件不存在: {path}")
        return pd.DataFrame()
    ind = pd.read_parquet(path)
    print(f"  [industry] 加载: {len(ind)} 只股票, {ind['industry'].nunique()} 个行业")
    return ind


def sector_neutralize_f3(
    df: pd.DataFrame,
    f3_zscore_col: str,
    industry_df: pd.DataFrame,
    method: str = "demean",
) -> pd.DataFrame:
    """对F3的截面z-score做行业中性化

    使用 qsearch.lib._neutralize_core.industry_neutralize()。
    输入/输出都是按 trade_date 分组的截面数据。

    Parameters
    ----------
    df : pd.DataFrame
        包含 F3 z-score、trade_date、stock_code 的panel
    f3_zscore_col : str
        F3 z-score列名
    industry_df : pd.DataFrame
        行业映射: stock_code → industry
    method : str
        "demean" 或 "zscore"

    Returns
    -------
    pd.DataFrame
        新增一列 {f3_zscore_col}_neutral 表示行业中性化后的因子值
    """
    # 先用stock_code对齐行业
    code_to_ind = dict(zip(industry_df["stock_code"], industry_df["industry"]))
    df["industry"] = df["stock_code"].map(code_to_ind)

    # 提取行业缺失的股票 (不参与中性化)
    has_ind = df["industry"].notna()
    n_missing = (~has_ind).sum()
    if n_missing > 0:
        print(f"  [neutralize] ⚠ {n_missing} 只股票无行业标注, 跳过中性化")

    # 逐日做行业中性化
    neutral_col = f"{f3_zscore_col}_neutral"
    df[neutral_col] = np.nan

    try:
        # 尝试导入qsearch的neutralize函数
        sys.path.insert(0, os.path.join(os.path.dirname(config.ROOT), ".."))
        from qsearch.lib._neutralize_core import industry_neutralize
    except ImportError:
        # 备用: 简单demean实现
        print("  [neutralize] ⚠ qsearch不可用, 使用内置简单demean")
        for d in sorted(df["trade_date"].unique()):
            mask = (df["trade_date"] == d) & has_ind
            if mask.sum() < 5:
                continue
            sub = df.loc[mask]
            fv = sub[f3_zscore_col].values
            inds = sub["industry"].values
            
            result = np.full(len(sub), 0.0)
            for ind_val in np.unique(inds):
                ind_mask = inds == ind_val
                if ind_mask.sum() < 3:
                    result[ind_mask] = 0.0
                    continue
                ind_mean = np.mean(fv[ind_mask])
                if method == "demean":
                    result[ind_mask] = fv[ind_mask] - ind_mean
                elif method == "zscore":
                    ind_std = np.std(fv[ind_mask])
                    result[ind_mask] = (fv[ind_mask] - ind_mean) / (ind_std + 1e-10)
            df.loc[mask, neutral_col] = result
        return df

    # 使用官方 industry_neutralize
    for d in sorted(df["trade_date"].unique()):
        mask = (df["trade_date"] == d) & has_ind
        if mask.sum() < 5:
            continue
        sub = df.loc[mask]
        fv = pd.Series(sub[f3_zscore_col].values, index=sub.index)
        ind = pd.Series(sub["industry"].values, index=sub.index)
        neutralized = industry_neutralize(fv, ind, method=method, min_group_size=3)
        df.loc[mask, neutral_col] = neutralized.values

    print(f"  [neutralize] ✓ 行业中性化完成 (method={method})")
    return df


def compute_all_factors(
    price_df: pd.DataFrame,
    moneyflow_df: Optional[pd.DataFrame] = None,
    factor_keys: Optional[List[str]] = None,
) -> pd.DataFrame:
    """计算所有指定因子, 返回带因子列和zscore列的DataFrame

    v5版: 只计算F3, 跳过F7/F15/F4/F10
    """
    if factor_keys is None:
        factor_keys = config.active_factor_keys()

    df = price_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    print(f"  [factor] 数据: {len(df):,} 行, "
          f"{df['trade_date'].nunique()} 交易日, "
          f"{df['stock_code'].nunique()} 只股票")

    # ── F3: 20日低波动 ──
    if any(k.startswith("F3") for k in factor_keys):
        print("  [factor] ▶ F3 20日低波动...")
        df["f3_raw"] = compute_f3(df)

    # ── F1: 成交额倒序 ──
    if any(k.startswith("F1") for k in factor_keys):
        print("  [factor] ▶ F1 成交额倒序(流动性溢价)...")
        df["f1_raw"] = compute_amount(df)

    # ── F2: 20日动量反转 ──
    if any(k.startswith("F2") for k in factor_keys):
        print("  [factor] ▶ F2 20日动量倒序(超跌反转)...")
        df["f2_raw"] = compute_mom20(df)

    # ── 截面z-score归一化 ──
    print("  [factor] ▷ 截面z-score归一化...")
    for fk in factor_keys:
        short = config.FACTOR_DEFS[fk]["name"].lower()
        col = f"{short}_raw"
        if col not in df.columns:
            continue
        z = cross_sectional_zscore(df[col], df["trade_date"])
        df[f"{short}_zscore"] = z.fillna(0)

    # ── 行业中性化 (所有因子) ──
    if config.NEUTRALIZE_INDUSTRY:
        ind_df = load_industry_map(config.DATA_DIR)
        if len(ind_df) > 0:
            for fk in factor_keys:
                short = config.FACTOR_DEFS[fk]["name"].lower()
                zcol = f"{short}_zscore"
                if zcol not in df.columns:
                    continue
                if df[zcol].isna().all():
                    continue
                print(f"  [factor] ▶ 行业中性化 ({short})...")
                df = sector_neutralize_f3(
                    df, zcol, ind_df,
                    method=config.INDUSTRY_METHOD,
                )
                neutral_col = f"{zcol}_neutral"
                if neutral_col in df.columns:
                    has_neutral = df[neutral_col].notna()
                    df.loc[has_neutral, zcol] = df.loc[has_neutral, neutral_col]
                    n_orig = (~has_neutral).sum()
                    if n_orig > 0:
                        print(f"  [neutralize] {short}: {has_neutral.sum()} 行中性化, "
                              f"{n_orig} 行保留原始值")

    print(f"  [factor] ✓ 完成: {len(df):,} 行, {df['trade_date'].nunique()} 交易日")
    return df
