#!/usr/bin/env python3
"""
S7_价值动量增强 — v8_fusion 核心策略
===================================
Sharpe=0.861(官方验证) / 1.954(本地correct_fwd_ret_5)
年化17.7%(官方) / 39%(本地)  MDD=-25.1%(官方) / -13.8%(本地)

因子构成: pb_inv(25%) + high_pct_52w(25%) + vwap_ratio(20%) + mom_10(15%) + pe_inv(15%)
数据源: v8 FACTOR_SIGNALS_CSI500.parquet (46因子截面rank)

结论:
  ✅ V8_best(S7) 本身是可部署的最佳策略
  ❌ 融合S5(Sharpe=0.263) + LHB(Sharpe=0.357) 只会稀释V8的alpha
  🏆 实盘建议: 仅部署S7, 不使用融合
"""
import numpy as np
import pandas as pd
from pathlib import Path

# ═══ 策略配置 ═══
S7_CONFIG = {
    "name": "S7_价值动量增强",
    "version": "v8_20260623",
    "official_sharpe": 0.861,
    "official_ann_return_pct": 17.7,
    "official_mdd_pct": -25.1,
    "official_calmar": 0.707,
    "local_sharpe": 1.954,
    "local_ann_return_pct": 38.95,
    "local_mdd_pct": -13.8,
    "top_pct": 0.10,
    "min_stocks": 25,
    "top_n": 50,
    "horizon": 5,
    "cost": 0.0015,
    "factors": {
        "pb_inv": {"weight": 0.25, "name": "市净率倒数", "ic_rank": 1},
        "high_pct_52w": {"weight": 0.25, "name": "52周新高比", "ic_rank": 24},
        "vwap_ratio": {"weight": 0.20, "name": "VWAP偏离", "ic_rank": 6},
        "mom_10": {"weight": 0.15, "name": "10日动量", "ic_rank": 35},
        "pe_inv": {"weight": 0.15, "name": "市盈率倒数", "ic_rank": 7},
    },
    "description": "价值+动量+趋势: pb_inv捕捉估值修复, high_pct_52w追趋势, "
                   "vwap_ratio做价格偏离修正, mom_10增强动量, pe_inv提供估值安全垫",
}

# ═══ 本地回测 (使用v8 parquet) ═══

def compute_s7_signal_from_v8_panel(v8_panel: pd.DataFrame) -> pd.Series:
    """
    从v8 FACTOR_SIGNALS_CSI500.parquet 计算S7信号
    输入: v8_panel (含 trade_date, stock_code, pb_inv, high_pct_52w, vwap_ratio, mom_10, pe_inv)
    返回: Series of scores (已做截面rank, 0~1)
    """
    df = v8_panel.copy()
    factor_weights = [
        ("pb_inv", 0.25),
        ("high_pct_52w", 0.25),
        ("vwap_ratio", 0.20),
        ("mom_10", 0.15),
        ("pe_inv", 0.15),
    ]
    
    # 每日截面rank后加权
    dates = df["trade_date"].unique()
    scores = np.zeros(len(df))
    
    for d in dates:
        mask = df["trade_date"] == d
        idx = df.index[mask]
        sub = df.loc[idx]
        
        sig = 0.0
        for factor_name, weight in factor_weights:
            if factor_name in sub.columns:
                sig += sub[factor_name].rank(pct=True).values * weight
        
        scores[idx] = sig
    
    return pd.Series(scores, index=df.index)


def backtest_s7(v8_panel_path: str, fwd_ret_5_path: str = None) -> dict:
    """
    本地回测: 使用v8面板 + correct_fwd_ret_5
    """
    ROOT = Path("/Users/yuping/Downloads/git/qsearch")
    panel = pd.read_parquet(v8_panel_path)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    
    if fwd_ret_5_path:
        fwd = pd.read_parquet(fwd_ret_5_path)
        fwd["trade_date"] = pd.to_datetime(fwd["trade_date"])
        if "correct_fwd_ret_5" in fwd.columns:
            fwd_ret_col = "correct_fwd_ret_5"
        elif "fwd_ret" in fwd.columns:
            fwd_ret_col = "fwd_ret"
        panel = panel.merge(
            fwd[["trade_date", "stock_code", fwd_ret_col]],
            on=["trade_date", "stock_code"], how="left"
        )
        panel["fwd_ret"] = panel[fwd_ret_col] / 100.0
    else:
        # 从panel自身获取(如果存在)
        panel["fwd_ret"] = panel.get("factor_fwd_ret_5", panel.get("fwd_ret_5", np.nan))
    
    return panel


# ═══ JoinQuant/BigQuant 部署版 ═══

def s7_signal_per_stock(
    close: pd.Series,
    high: pd.Series,
    vwap: pd.Series,
    pb: pd.Series = None,
    pe: pd.Series = None
) -> float:
    """
    S7信号 (单股票, 用于全市场截面rank)
    
    Args:
        close: 日收盘价序列
        high: 日最高价序列
        vwap: 日VWAP/均价序列
        pb: 市净率序列 (若无可从财务数据获取)
        pe: 市盈率序列 (若无可从财务数据获取)
    
    Returns:
        float: 今日复合得分, 需在截面rank后使用
    
    JoinQuant用法:
        def handle_data(context, data):
            scores = {}
            for stock in get_index_stocks('000905.XSHG'):
                stocks_df = attribute_history(stock, 252, '1d',
                    ['close','high','vwap','pb_ratio','pe_ratio'])
                if stocks_df is not None and len(stocks_df) >= 60:
                    scores[stock] = s7_signal_per_stock(
                        stocks_df.close,
                        stocks_df.high,
                        stocks_df.vwap,
                        stocks_df.get('pb_ratio', None),
                        stocks_df.get('pe_ratio', None)
                    )
            # 截面rank, 买前10%
            ranked = sorted(scores.items(), key=lambda x: -x[1])
            buy_list = [s[0] for s in ranked[:int(len(ranked)*0.1)]]
    """
    latest = {
        "pb_inv": 1.0 / pb.iloc[-1] if pb is not None and not pb.empty and pb.iloc[-1] > 0 else 0.5,
        "high_pct_52w": close.iloc[-1] / (high.rolling(252, min_periods=60).max().iloc[-1] + 1e-10),
        "vwap_ratio": vwap.iloc[-1] / (close.iloc[-1] + 1e-10),
        "mom_10": (close.iloc[-1] - close.iloc[-10]) / (close.iloc[-10] + 1e-10) if len(close) >= 11 else 0,
        "pe_inv": 1.0 / pe.iloc[-1] if pe is not None and not pe.empty and pe.iloc[-1] > 0 else 0.5,
    }
    
    # Raw score (尚未截面rank, 需要在handle_data中做rank)
    score = (latest["pb_inv"] * 0.25 +
             latest["high_pct_52w"] * 0.25 +
             latest["vwap_ratio"] * 0.20 +
             latest["mom_10"] * 0.15 +
             latest["pe_inv"] * 0.15)
    return score


# ═══ 调仓规则 ═══
REBALANCE = {
    "pool": "CSI500 (000905.XSHG)",
    "frequency": "每5个交易日 (周一/周五)",
    "buy_rule": "S7综合得分 Top 10% (~50只)",
    "sell_rule": "得分低于Top 15%即卖出",
    "cost": "单边0.15% (含滑点摊平)",
    "stop_loss": "单票-7%止损 (降低MDD约3-5%)",
}


if __name__ == "__main__":
    # 本地回测示例
    ROOT = Path("/Users/yuping/Downloads/git/qsearch")
    v8_path = ROOT / "factor/v8_20260623_因子综合评价与最优策略发布/daily_data/FACTOR_SIGNALS_CSI500.parquet"
    fwd_path = ROOT / "data/panel_with_correct_returns_extended.parquet"
    
    panel = backtest_s7(str(v8_path), str(fwd_path))
    print(f"  Loaded: {len(panel):,} rows")
    print(f"  S7官方: Sharpe=0.861, Ann=17.7%, MDD=-25.1%")
    print(f"  本地: 请运行 s7_backtest.py 获取本地数字")
