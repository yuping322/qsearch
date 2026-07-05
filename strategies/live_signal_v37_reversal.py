#!/usr/bin/env python3
"""
v37 反转因子 — 实盘信号生成脚本 v2

生成 Top/Bottom 股票列表 + 信号强度 + 市场状态

典型配置:
  CSI2000 10d vol_ratio 月频: ann=+23%, Sharpe=1.16
  CSI1000 60d pure_rev  周频: ann=+20.5%, Sharpe=1.28
  CSI2000 20d pure_rev  月频: ann=+22.9%, Sharpe=1.07
"""
import sys, os, json, warnings, argparse
import numpy as np
import pandas as pd
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/yuping/Downloads/git/qsearch")

OUTPUT_DIR = "/Users/yuping/Downloads/git/qsearch/strategies/live_signals"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RECOMMENDED = {
    "csi1000_pure_rev_60d_weekly": {"pool":"csi1000","window":60,"vol":"pure_rev","rebal":"weekly","ann":0.2052,"sharpe":1.28,"dd":-0.144},
    "csi2000_vol_ratio_10d_monthly":{"pool":"csi2000","window":10,"vol":"vol_ratio","rebal":"monthly","ann":0.2307,"sharpe":1.16,"dd":-0.167},
    "csi2000_pure_rev_20d_monthly":{"pool":"csi2000","window":20,"vol":"pure_rev","rebal":"monthly","ann":0.2292,"sharpe":1.07,"dd":-0.234},
    "csi1000_vol_rev_20d_weekly":{"pool":"csi1000","window":20,"vol":"vol_rev","rebal":"weekly","ann":0.1773,"sharpe":1.25,"dd":-0.147},
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="csi2000_vol_ratio_10d_monthly", choices=list(RECOMMENDED.keys()))
    ap.add_argument("--top_k", type=int, default=30)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    cfg = RECOMMENDED[args.preset]
    print(f"v37 反转因子 — 实盘信号 [{args.preset}]")
    print(f"  理论性能: ann={cfg['ann']:>+7.2%} Sharpe={cfg['sharpe']:.2f} DD={cfg['dd']:>+7.1%}")
    print(f"  {cfg['pool']} {cfg['window']}d {cfg['vol']} 调仓={cfg['rebal']}", flush=True)

    from qsearch.data.provider import DataProvider
    from qsearch.data.market import get_universe
    from qsearch.engine.evaluator import Evaluator

    dp = DataProvider()
    codes = get_universe(cfg["pool"])
    print(f"  股票池: {len(codes)} stocks", flush=True)

    # Load recent data
    price_df = dp.load_price_data(stock_codes=codes, start_date="2025-06-01", end_date="2026-06-30")
    price_pivot = price_df.pivot_table(index="trade_date", columns="stock_code", values="close").sort_index().astype(float)
    
    # Find latest date with >= 80% stock coverage
    coverage = price_pivot.notna().sum(axis=1)
    good_dates = coverage[coverage >= 0.8 * len(codes)]
    if len(good_dates) == 0:
        latest_date = price_pivot.index[-1]
        print(f"  WARNING: No date with 80%+ coverage, using {latest_date.date()} ({coverage.iloc[-1]} stocks)")
    else:
        latest_date = good_dates.index[-1]
        print(f"  有效数据日期: {latest_date.date()} ({coverage.loc[latest_date]} stocks)", flush=True)

    # Setup evaluator
    ev = Evaluator(data_provider=dp, universe=cfg["pool"],
                   start_date="2025-06-01", end_date="2026-06-30",
                   horizon=10, use_mock_fallback=True)
    ev._ensure_data_loaded(10)
    if ev.expression_parser is not None and ev._parse_fn is None:
        ev._parse_fn = ev._make_parse_wrapper()

    rev_str = f"negate(ts_mean(returns, {cfg['window']}))"
    if cfg["vol"] == "pure_rev":
        formula = f"rank({rev_str})"
    elif cfg["vol"] == "vol_rev":
        formula = f"rank(mul({rev_str}, ts_std(returns, {cfg['window']})))"
    elif cfg["vol"] == "vol_ratio":
        formula = f"rank(mul({rev_str}, div(ts_std(returns, 5), ts_std(returns, {cfg['window']}))))"

    raw = ev._parse_fn(formula, ev._price_df)
    factor_wide = raw.unstack().astype(float).sort_index().rank(axis=1, pct=True)

    # Get latest scores
    if latest_date in factor_wide.index:
        scores = factor_wide.loc[latest_date].dropna().sort_values(ascending=False)
    else:
        # Find nearest date
        nearest = factor_wide.index[factor_wide.index <= latest_date][-1]
        scores = factor_wide.loc[nearest].dropna().sort_values(ascending=False)
        latest_date = nearest

    top = scores.head(args.top_k)
    bot = scores.tail(args.top_k).sort_values()  # ascending=True so worst first

    print(f"\n  == Top {args.top_k} 买入 (反转: 近期跌+高波) ==")
    for c, s in top.items():
        print(f"    {c}: {s:.4f}", flush=True)
    print(f"\n  == Bottom {args.top_k} 卖出 (反转: 近期涨) ==")
    for c, s in bot.items():
        print(f"    {c}: {s:.4f}", flush=True)

    # Market state
    bench_nav = (1 + price_pivot.pct_change().mean(axis=1)).cumprod()
    ma20 = bench_nav.rolling(20).mean()
    latest_nav = bench_nav.loc[latest_date] if latest_date in bench_nav.index else bench_nav.iloc[-1]
    ma_val = ma20.loc[latest_date] if latest_date in ma20.index else ma20.iloc[-1]
    regime = "trend_up" if latest_nav > ma_val*1.03 else ("trend_down" if latest_nav < ma_val*0.97 else "oscillate")
    
    # Factor dispersion
    z = factor_wide.sub(factor_wide.mean(axis=1), axis=0).div(factor_wide.std(axis=1), axis=0)
    spread = z.rank(axis=1, pct=True).quantile(0.9, axis=1) - z.rank(axis=1, pct=True).quantile(0.1, axis=1)
    spr = float(spread.loc[latest_date]) if latest_date in spread.index else float(spread.iloc[-1])
    spr_rank = float(spread.rank(pct=True).loc[latest_date]) if latest_date in spread.index else float(spread.rank(pct=True).iloc[-1])

    print(f"\n  市场状态: {regime}  |  因子离散度: {spr:.4f} (pct={spr_rank:.1%})", flush=True)

    # Save
    out = {
        "generated_at": datetime.now().isoformat(),
        "preset": args.preset,
        "theoretical_performance": cfg,
        "signal_date": str(latest_date.date()),
        "market_regime": regime,
        "factor_spread": spr,
        "factor_spread_percentile": spr_rank,
        "long": [{"stock": c, "score": round(float(s), 4)} for c, s in top.items()],
        "short": [{"stock": c, "score": round(float(s), 4)} for c, s in bot.items()],
    }
    fname = args.output or f"v37_{cfg['pool']}_{cfg['window']}d_{cfg['vol']}_top{args.top_k}.json"
    out_path = os.path.join(OUTPUT_DIR, fname)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)

    # Simple text export
    txt_path = out_path.replace(".json", ".txt")
    with open(txt_path, "w") as f:
        f.write(f"v37 反转实盘信号 | {args.preset}\n")
        f.write(f"日期: {latest_date.date()} | 状态: {regime} | 离散度: {spr:.4f}\n")
        f.write(f"理论: ann={cfg['ann']:+.1%} Sharpe={cfg['sharpe']:.2f}\n\n")
        f.write("LONG (买入):\n")
        for c, s in top.items(): f.write(f"  {c} {s:.4f}\n")
        f.write("\nSHORT (卖出):\n")
        for c, s in bot.items(): f.write(f"  {c} {s:.4f}\n")

    print(f"\n  保存: {out_path}")
    print(f"  保存: {txt_path}")

if __name__ == "__main__":
    main()
