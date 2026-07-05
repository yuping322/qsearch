#!/usr/bin/env python3
"""
因子计算引擎 — S5+F7+F15+F3+v8增强+LHB事件驱动

三层因子:
  Layer1 S5: F7(52周新高,动量) + F15(资金流强度,主力) + F3(20日低波,防御)
  Layer2 v8: F1(成交额倒序,流动性溢价) + F2(20日动量倒序,反转)
  Layer3 LHB: 龙虎榜净买入强度(事件驱动Alpha)

数据依赖:
  - OHLCV日线: F7, F3, F1, F2
  - Tushare资金流: F15 (buy_lg_vol, sell_lg_vol)
  - Tushare龙虎榜: LHB (lhb_detail_full.parquet)
"""
import numpy as np
import pandas as pd
import os, gc
from typing import Optional, List

import config


# ==============================
# Layer 1: S5核心因子
# ==============================

def compute_f7(panel: pd.DataFrame) -> pd.Series:
    """F7: 52周新高比率 = close / ts_max(high, 252)"""
    grp = panel.groupby("stock_code")["high"]
    high_252 = grp.transform(lambda x: x.rolling(252, min_periods=60).max())
    result = panel["close"] / high_252.replace(0, 1e-10)
    return result.fillna(0.5)


def compute_f3(panel: pd.DataFrame) -> pd.Series:
    """F3: 20日低波动 = -ts_std(returns, 20)"""
    ret = panel.groupby("stock_code")["pct_change"].transform(
        lambda x: x / 100.0
    )
    vol = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(20, min_periods=5).std()
    )
    return (-vol).fillna(0.0)


def compute_f15(panel: pd.DataFrame) -> pd.Series:
    """F15: 资金流强度 = buy_lg_vol / (buy_lg_vol + sell_lg_vol)"""
    buy = panel["buy_lg_vol"].values
    sell = panel["sell_lg_vol"].values
    denom = buy + sell
    result = np.full(len(buy), np.nan)
    has_data = ~np.isnan(denom)
    result[has_data] = np.where(
        denom[has_data] > 0,
        buy[has_data] / (denom[has_data] + 1e-10),
        0.5
    )
    return pd.Series(result, index=panel.index)


# ==============================
# Layer 2: v8_best增强因子
# ==============================

def compute_f1_amount_rev(panel: pd.DataFrame) -> pd.Series:
    """F1: 成交额倒序 = -amount_ma5

    低成交额股票有流动性溢价 (IC=-0.0455 来自v8验证).
    """
    amt = panel.groupby("stock_code")["amount"].transform(
        lambda x: x.rolling(5, min_periods=2).mean()
    )
    return (-amt).fillna(0.0)


def compute_f2_mom20_rev(panel: pd.DataFrame) -> pd.Series:
    """F2: 20日动量倒序 = -cumret_20

    A股反转效应>动量效应 (IC=-0.0184 来自v8验证).
    """
    ret = panel.groupby("stock_code")["pct_change"].transform(
        lambda x: x / 100.0
    )
    cumret = ret.groupby(panel["stock_code"]).transform(
        lambda x: x.rolling(20, min_periods=5).apply(
            lambda y: np.prod(1 + y) - 1, raw=True
        )
    )
    return (-cumret).fillna(0.0)


# ==============================
# Layer 3: LHB事件驱动
# ==============================

def load_lhb_signals(lhb_path: str, data_dir: str) -> pd.DataFrame:
    """加载龙虎榜数据并提取净买入强度信号

    生成两种信号:
      lhb_raw: 净买额/流通市值, 值为实际比率(稀疏, 大部分NaN)
      lhb_decay: 按5日衰减的事件信号

    Returns
    -------
    pd.DataFrame with columns: trade_date, stock_code, lhb_raw, lhb_decay
    """
    if not os.path.exists(lhb_path):
        print(f"  [LHB] ⚠ 龙虎榜数据不存在: {lhb_path}")
        return pd.DataFrame()

    d = pd.read_parquet(lhb_path)

    # 列名转换
    d = d.rename(columns={
        "上榜日": "trade_date",
        "代码": "stock_code_raw",
        "龙虎榜净买额": "net_buy",
        "流通市值": "market_cap",
    })

    # 只保留有数据的行
    d = d.dropna(subset=["net_buy", "market_cap"])

    # 转换代码格式: "002655" → "sz.002655" or "sh.002655"
    def format_code(c):
        c = str(c).strip().zfill(6)
        prefix = "sh." if c.startswith("6") else "sz."
        # Try both prefixes
        d1 = f"{prefix}{c}"
        d2 = f"{'sh.' if c.startswith('0') or c.startswith('3') else 'sz.'}{c}"
        return d1  # Use standard first, check existence at runtime

    d["stock_code"] = d["stock_code_raw"].apply(format_code)
    d["trade_date"] = pd.to_datetime(d["trade_date"])

    # 净买额/流通市值比率, 截断异常值
    d["net_buy_ratio"] = d["net_buy"] / d["market_cap"].replace(0, np.nan)
    d["net_buy_ratio"] = d["net_buy_ratio"].clip(-0.05, 0.05)

    # 当日信号 = 净买入比率 (稀疏信号)
    signals = d[["trade_date", "stock_code", "net_buy_ratio"]].copy()
    signals["lhb_raw"] = signals["net_buy_ratio"]
    signals = signals.drop(columns=["net_buy_ratio"])

    # 按stock_code排序
    signals = signals.sort_values(["stock_code", "trade_date"])
    signals = signals.drop_duplicates(subset=["trade_date", "stock_code"])

    # 衰减信号: 事件后5日线性衰减
    decay_list = []
    for code, grp in signals.groupby("stock_code"):
        grp = grp.sort_values("trade_date")
        # 为每个LHB事件生成后续5天的衰减信号
        for _, row in grp.iterrows():
            event_date = row["trade_date"]
            raw_val = row["lhb_raw"]
            for day in range(5):
                decay_date = event_date + pd.Timedelta(days=day + 1)
                if decay_date.weekday() < 5:  # 仅交易日
                    decay_factor = 1.0 - day / 5.0
                    decay_list.append({
                        "trade_date": decay_date,
                        "stock_code": code,
                        "lhb_decay": raw_val * decay_factor,
                    })

    if decay_list:
        decay_df = pd.DataFrame(decay_list)
        decay_df = decay_df.drop_duplicates(subset=["trade_date", "stock_code"])
    else:
        decay_df = pd.DataFrame(columns=["trade_date", "stock_code", "lhb_decay"])

    print(f"  [LHB] 加载: {len(signals):,} 事件日信号, "
          f"{decay_df['trade_date'].nunique() if len(decay_df) else 0} 交易日衰减")
    return signals, decay_df


def merge_lhb_signals(
    df: pd.DataFrame,
    signals: pd.DataFrame,
    decay_df: pd.DataFrame,
) -> pd.DataFrame:
    """将LHB信号合并到主数据框

    使用左连接: 有LHB的股票拿到信号值, 没有的为NaN
    """
    # 当日信号
    df = df.merge(signals[["trade_date", "stock_code", "lhb_raw"]],
                  on=["trade_date", "stock_code"], how="left")

    # 衰减信号
    if len(decay_df) > 0:
        df = df.merge(decay_df[["trade_date", "stock_code", "lhb_decay"]],
                      on=["trade_date", "stock_code"], how="left")
    else:
        df["lhb_decay"] = np.nan

    return df


# ==============================
# 工具函数
# ==============================

def cross_sectional_zscore(series: pd.Series, group: pd.Series) -> pd.Series:
    """截面z-score归一化（按交易日分组）"""
    return series.groupby(group).transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-10)
    )


# ==============================
# 主入口
# ==============================

def compute_all_factors(
    price_df: pd.DataFrame,
    moneyflow_df: Optional[pd.DataFrame] = None,
    lhb_path: Optional[str] = None,
    factor_keys: Optional[List[str]] = None,
) -> pd.DataFrame:
    """计算所有指定因子, 返回带因子列和zscore列的DataFrame

    Parameters
    ----------
    price_df : pd.DataFrame
        OHLCV日线数据
    moneyflow_df : pd.DataFrame, optional
        资金流数据
    lhb_path : str, optional
        龙虎榜全量数据parquet路径
    factor_keys : list, optional
        需要计算的因子, 默认全部6个

    Returns
    -------
    pd.DataFrame
        原始数据 + f*_raw + f*_zscore 列
    """
    if factor_keys is None:
        factor_keys = config.active_factor_keys()

    df = price_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    print(f"\n  [factor] 基础数据: {len(df):,} 行, "
          f"{df['trade_date'].nunique()} 交易日, {df['stock_code'].nunique()} 只股票")

    # ===== Layer 1: S5核心因子 =====
    s5_keys = [k for k in factor_keys
               if config.FACTOR_DEFS[k].get("layer") == "S5"]

    # F7: 52周新高
    if any(k.startswith("F7") for k in s5_keys):
        print("  [factor] ▶ F7 52周新高 (S5核心·动量)...")
        df["f7_raw"] = compute_f7(df)

    # F3: 20日低波动
    if any(k.startswith("F3") for k in s5_keys):
        print("  [factor] ▶ F3 20日低波动 (S5核心·防御)...")
        df["f3_raw"] = compute_f3(df)

    # F15: 资金流强度 (需要merge资金流数据)
    mf_keys_in_s5 = [k for k in s5_keys if k.startswith("F15")]
    if mf_keys_in_s5:
        print("  [factor] ▶ F15 资金流强度 (S5核心·主力)...")
        # 优先用df已有的buy_lg_vol/sell_lg_vol(已在run.py的load_moneyflow中merge)
        if "buy_lg_vol" in df.columns:
            pass  # columns already in df, use directly
        elif moneyflow_df is not None and "buy_lg_vol" in moneyflow_df.columns:
            key_cols = ["trade_date", "stock_code"]
            mf_merge = moneyflow_df[key_cols + ["buy_lg_vol", "sell_lg_vol"]].copy()
            mf_merge["trade_date"] = pd.to_datetime(mf_merge["trade_date"])
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            df = df.merge(mf_merge, on=key_cols, how="left")
        if "buy_lg_vol" in df.columns:
            df["f15_raw"] = compute_f15(df)
            df = df.drop(columns=["buy_lg_vol", "sell_lg_vol"])
            mf_count = df["f15_raw"].notna().sum()
            print(f"         F15有数据: {mf_count:,} 行 "
                  f"({mf_count/len(df)*100:.1f}%覆盖率)")
        else:
            print("    ⚠ 无资金流数据, F15设为NaN")
            df["f15_raw"] = np.nan

    # ===== Layer 2: v8_best增强因子 =====
    v8_keys = [k for k in factor_keys
               if config.FACTOR_DEFS[k].get("layer") == "v8_best"]

    if any(k.startswith("F1") for k in v8_keys):
        print("  [factor] ▶ F1 成交额倒序 (v8增强·流动性溢价)...")
        df["f1_raw"] = compute_f1_amount_rev(df)

    if any(k.startswith("F2") for k in v8_keys):
        print("  [factor] ▶ F2 20日动量倒序 (v8增强·超跌反转)...")
        df["f2_raw"] = compute_f2_mom20_rev(df)

    # ===== Layer 3: LHB事件驱动 =====
    lhb_keys = [k for k in factor_keys
                if config.FACTOR_DEFS[k].get("layer") == "LHB"]
    if lhb_keys and lhb_path and os.path.exists(lhb_path):
        print("  [factor] ▶ LHB 龙虎榜净买入强度 (事件驱动)...")
        lhb_signals, lhb_decay = load_lhb_signals(lhb_path, config.DATA_DIR)
        if len(lhb_signals) > 0:
            df = merge_lhb_signals(df, lhb_signals, lhb_decay)
            # 组合当日信号和衰减信号: 用当日, 无则用衰减
            df["lhb_raw"] = df["lhb_raw"].fillna(df["lhb_decay"])
            df = df.drop(columns=["lhb_decay"])
            lhb_count = df["lhb_raw"].notna().sum()
            print(f"         LHB有数据: {lhb_count:,} 行 "
                  f"({lhb_count/len(df)*100:.2f}%覆盖率)")
        else:
            print("    ⚠ 无LHB数据")
            df["lhb_raw"] = np.nan
    elif lhb_keys:
        print("  [factor] ⚠ 跳过LHB (路径不存在或未指定)")
        df["lhb_raw"] = np.nan

    # ===== 截面z-score归一化 =====
    print("  [factor] ▷ 截面z-score归一化...")
    for fk in factor_keys:
        short = config.FACTOR_DEFS[fk]["name"].lower()
        col = f"{short}_raw"
        if col not in df.columns:
            continue
        z = cross_sectional_zscore(df[col], df["trade_date"])
        # LHB信号是稀疏的, 归一化时仅对非NaN值做
        if fk.startswith("LHB"):
            z = z.fillna(0)  # 无事件 → 信号为0
        df[f"{short}_zscore"] = z.fillna(0)

    print(f"  [factor] ✓ 完成: {len(df):,} 行, "
          f"{df['trade_date'].nunique()} 交易日")
    return df
