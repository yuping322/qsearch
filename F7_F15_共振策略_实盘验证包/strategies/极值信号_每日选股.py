#!/usr/bin/env python3
"""
极值信号 + 集中持仓 — 每日实盘选股信号
==========================================
基于回测发现的最佳策略:
  策略1 (主力): F7(52周新高) z>2.0 Top5  —— 62.5%胜率, 136笔, 56%在市
  策略2 (激进): F7 z>2.33 Top5            —— 61.7%胜率, 60笔, 25%在市
  策略3 (稳):   F7+F15共振 z>0 Top10     —— 59.1%胜率, 242笔, 100%在市
  策略4 (集中): F1+F7 z>2.33 Top3         —— 65.3%胜率, 49笔, 20%在市

用法:
  .venv/bin/python strategies/极值信号_每日选股.py [--date 2025-12-31] [--pool csi1000]

输出:
  标准输出: 当前选股信号
  output/signals/selected_stocks_YYYY-MM-DD.json
"""

import sys, os, warnings, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "output", "signals")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_factors(pool="csi1000", target_date=None):
    """Load price+moneyflow data, compute factors, return dataframe for target_date."""
    from qsearch.data.provider import DataProvider
    from qsearch.lib.expression import parse_expression
    
    # Determine date window needed
    # F7 needs 252 days lookback, F1 needs 5 days
    if target_date:
        from datetime import datetime, timedelta
        end = datetime.strptime(target_date, "%Y-%m-%d")
        start = (end - timedelta(days=400)).strftime("%Y-%m-%d")  # generous lookback
    else:
        end_str = None
        start = "2021-01-01"
    
    print(f"加载数据: {pool} (截至{target_date or '最新'})...", flush=True)
    dp = DataProvider()
    
    if target_date:
        from datetime import datetime, timedelta
        end_dt = datetime.strptime(target_date, "%Y-%m-%d")
        start_dt = end_dt - timedelta(days=400)
        df = dp.load_price_data(universe=pool, start_date=start_dt.strftime("%Y-%m-%d"),
                                end_date=target_date)
    else:
        df = dp.load_price_data(universe=pool, start_date=start)
    
    if df is None or len(df) == 0:
        print("错误: 无法加载数据!")
        return None
    
    codes = df["stock_code"].unique().tolist()
    print(f"  价格数据: {len(df)}行, {len(codes)}股", flush=True)
    
    # Try loading moneyflow data
    try:
        mf = dp.load_tushare_data("moneyflow", codes, 
                                   df["trade_date"].min().strftime("%Y-%m-%d") if hasattr(df["trade_date"].min(), "strftime") else "2021-01-01",
                                   target_date or "2025-12-31")
        if mf is not None and len(mf) > 0:
            avail = [c for c in ["buy_lg_vol","sell_lg_vol"] if c in mf.columns]
            df = df.merge(mf[["stock_code","trade_date"]+avail],
                         on=["stock_code","trade_date"], how="left")
            print(f"  资金流数据: {len(mf)}行", flush=True)
    except Exception as e:
        print(f"  MF警告: {e}", flush=True)
    
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    
    # Compute factors
    factors = {
        "F1": parse_expression("zscore(close / ts_mean(close, 5) - 1)")(df),
        "F7": parse_expression("zscore(close / ts_max(high, 252))")(df),
    }
    factors["F15"] = parse_expression(
        "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))")(df)
    
    for k, v in factors.items():
        df[k] = np.asarray(v, dtype=float)
    
    df["F1F7"] = df["F1"] + df["F7"]
    df["F7F15"] = df["F7"] + df["F15"]
    
    print(f"  因子计算完成", flush=True)
    return df


def generate_signals(df, target_date, pool="csi1000"):
    """Generate buy signals for target_date using all strategy variants."""
    from datetime import datetime, timedelta
    
    if isinstance(target_date, str):
        target_date = datetime.strptime(target_date, "%Y-%m-%d")
    
    # Find the closest trading day
    all_dates = sorted(df["trade_date"].unique())
    target_dt = target_date
    
    # Try exact match
    s = df[df["trade_date"] == pd.Timestamp(target_dt)]
    if len(s) == 0:
        # Find nearest date
        nearest = min(all_dates, key=lambda d: abs((d - pd.Timestamp(target_dt)).days))
        print(f"  日期 {target_date.date()} 无数据, 最近交易日前移: {nearest.date()}", flush=True)
        s = df[df["trade_date"] == nearest]
        target_dt = nearest
    
    print(f"\n{'='*70}")
    print(f"  每日选股信号 — {target_dt}")
    print(f"{'='*70}", flush=True)
    
    results = {}
    
    # ─── 策略1: F7 z>2.0 Top5 (主力) ───
    strategy = "F7_z2.0_Top5"
    subset = s.dropna(subset=["F7"]).copy()
    mask = subset["F7"] > 2.0
    q = subset[mask].sort_values("F7", ascending=False)
    selected = q.head(5)
    
    signals = []
    for _, row in selected.iterrows():
        signals.append({
            "stock_code": row["stock_code"],
            "名称": row.get("名称", "?"),
            "F7": round(row["F7"], 3),
            "close": float(row["close"]) if not pd.isna(row.get("close")) else 0,
            "pct_change": row.get("pct_change"),
        })
    
    results[strategy] = {
        "desc": "62.5%胜率, 136笔, 56%在市, MDD=-39.2%",
        "z_threshold": 2.0,
        "top_n": 5,
        "total_qualified": len(q),
        "signals": signals,
    }
    
    _print_signals(f"[策略1][主力] F7 z>2.0 Top5", results[strategy])
    
    # ─── 策略2: F7 z>2.33 Top5 (激进) ───
    strategy = "F7_z2.33_Top5"
    mask = subset["F7"] > 2.33
    q = subset[mask].sort_values("F7", ascending=False)
    selected = q.head(5)
    
    signals = []
    for _, row in selected.iterrows():
        signals.append({
            "stock_code": row["stock_code"],
            "名称": row.get("名称", "?"),
            "F7": round(row["F7"], 3),
            "close": float(row["close"]) if not pd.isna(row.get("close")) else 0,
        })
    
    results[strategy] = {
        "desc": "61.7%胜率, 60笔, 25%在市, MDD=-27.7%",
        "z_threshold": 2.33,
        "top_n": 5,
        "total_qualified": len(q),
        "signals": signals,
    }
    
    _print_signals(f"[策略2][激进] F7 z>2.33 Top5", results[strategy])
    
    # ─── 策略3: F7+F15 z>0 Top10 (稳) ───
    strategy = "F7_F15_z0_Top10"
    if "F15" in s.columns:
        subset2 = s.dropna(subset=["F7", "F15"]).copy()
        mask = (subset2["F7"] > 0) & (subset2["F15"] > 0)
        q = subset2[mask].copy()
        q["SCORE"] = q["F7"] + q["F15"]
        q = q.sort_values("SCORE", ascending=False)
        selected = q.head(10)
        
        signals = []
        for _, row in selected.iterrows():
            signals.append({
                "stock_code": row["stock_code"],
                "名称": row.get("名称", "?"),
                "F7": round(row["F7"], 3),
                "F15": round(row["F15"], 3),
                "SCORE": round(row["SCORE"], 3),
                "close": float(row["close"]) if not pd.isna(row.get("close")) else 0,
            })
        
        results[strategy] = {
            "desc": "59.1%胜率, 242笔, 100%在市, MDD=-24.9%",
            "top_n": 10,
            "total_qualified": len(q),
            "signals": signals,
        }
        
        _print_signals(f"[策略3][稳健] F7+F15共振 z>0 Top10", results[strategy])
    else:
        print(f"\n  [策略3][稳健] 跳过: 无资金流数据")
    
    # ─── 策略4: F1+F7 z>2.33 Top3 (集中) ───
    strategy = "F1_F7_z2.33_Top3"
    subset3 = s.dropna(subset=["F1", "F7"]).copy()
    mask = (subset3["F1"] > 2.33) & (subset3["F7"] > 2.33)
    q = subset3[mask].copy()
    q["SCORE"] = q["F1"] + q["F7"]
    q = q.sort_values("SCORE", ascending=False)
    selected = q.head(3)
    
    signals = []
    for _, row in selected.iterrows():
        signals.append({
            "stock_code": row["stock_code"],
            "名称": row.get("名称", "?"),
            "F1": round(row["F1"], 3),
            "F7": round(row["F7"], 3),
            "SCORE": round(row["SCORE"], 3),
            "close": float(row["close"]) if not pd.isna(row.get("close")) else 0,
        })
    
    results[strategy] = {
        "desc": "65.3%胜率, 49笔, 20%在市, MDD=-43.0%",
        "z_threshold": 2.33,
        "top_n": 3,
        "total_qualified": len(q),
        "signals": signals,
    }
    
    _print_signals(f"[策略4][集中] F1+F7 z>2.33 Top3", results[strategy])
    
    # ─── 保存 ───
    save_path = os.path.join(OUTPUT_DIR, f"signals_{str(target_dt.date())}.json")
    with open(save_path, "w") as f:
        json.dump({
            "date": str(target_dt.date()),
            "pool": pool,
            "generated": str(pd.Timestamp.now()),
            "strategies": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {save_path}", flush=True)
    
    return results


def _print_signals(label, data):
    print(f"\n  {label}")
    print(f"  描述: {data['desc']}")
    print(f"  符合条件股票: {data.get('total_qualified', 0)}只")
    print(f"  选前{data.get('top_n', 0)}只:")
    for s in data["signals"]:
        detail = " | ".join(f"{k}={v}" for k, v in s.items() if k not in ["stock_code", "名称"])
        print(f"    {s['stock_code']:<12s} {s.get('名称', ''):>8s} | {detail}")
    print()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--date", default=None, help="指定日期 (默认最新交易日)")
    args = parser.parse_args()
    
    if args.date:
        target_date = args.date
    else:
        from datetime import datetime
        target_date = datetime.now().strftime("%Y-%m-%d")
    
    # Load data
    df = load_factors(args.pool, target_date)
    if df is None:
        print("数据加载失败!")
        return
    
    # Generate signals
    generate_signals(df, target_date, args.pool)


if __name__ == "__main__":
    main()
