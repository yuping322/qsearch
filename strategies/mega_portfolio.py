#!/usr/bin/env python3
"""超级稳定组合回测 — 多池子 × 多周期 × 多风格

Design: 16个独立子策略, 等权/风险平价组合
- 3个池子: CSI500, HS300, CSI1000
- 3个周期: 短(h=2), 中(h=5), 长(h=20)
- 4个风格: 反转, 动量, 低波动, 综合
"""
import sys, os, json, math, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from qsearch.data.provider import DataProvider
from qsearch.services.offline.backtest import enable_api_context, api_context, run_factor_backtest

enable_api_context()
OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

PERIOD, END = "2018-01-01", "2025-12-31"
COST = 0.0015

# ─── 16 策略 ───
# (name_short, name_cn, pool, expression, h, style, timeframe)
STRATEGIES = [
    # ── 短周期 (h=2, ~2天调仓) ──
    ("csi500_reversal_1w",    "中证500·短期反转",  "csi500",  "rank(-1 * ts_sum(returns, 5))",   2, "反转", "短"),
    ("hs300_reversal_2w",     "沪深300·短期反转",  "hs300",   "rank(-1 * ts_sum(returns, 10))",  2, "反转", "短"),
    ("csi1000_lowvol_20d",    "中证1000·低波动",   "csi1000", "rank(-1 * ts_std(returns, 20))",   2, "低波", "短"),

    # ── 中周期 (h=5, ~周频) ──
    ("csi500_52w_high",       "中证500·52周新高",   "csi500",  "rank(close / ts_max(close, 252))", 5, "动量", "中"),
    ("csi500_lowvol_60d",     "中证500·低波动60d",   "csi500",  "rank(-1 * ts_std(returns, 60))",   5, "低波", "中"),
    ("csi500_mom_vol_combo",  "中证500·动量+波动率", "csi500",  "rank(ts_sum(returns, 20)) * rank(-1 * ts_std(returns, 10))", 5, "综合", "中"),
    ("hs300_lowvol_60d",      "沪深300·低波动60d",  "hs300",   "rank(-1 * ts_std(returns, 60))",   5, "低波", "中"),
    ("hs300_mom_60d",         "沪深300·动量60d",    "hs300",   "rank(ts_sum(returns, 60))",         5, "动量", "中"),
    ("hs300_reversal_1w",     "沪深300·周反转",     "hs300",   "rank(-1 * ts_sum(returns, 5))",    5, "反转", "中"),
    ("csi1000_lowvol_60d",    "中证1000·低波动60d",  "csi1000", "rank(-1 * ts_std(returns, 60))",   5, "低波", "中"),
    ("csi1000_mom_vol_combo", "中证1000·动量+波动率","csi1000", "rank(ts_sum(returns, 20)) * rank(-1 * ts_std(returns, 10))", 5, "综合", "中"),
    ("csi1000_anti_beta",     "中证1000·对抗Beta",  "csi1000", "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 60))", 5, "综合", "中"),

    # ── 长周期 (h=20, ~月频) ──
    ("csi500_52w_high_long",  "中证500·52周新高(月)","csi500",  "rank(close / ts_max(close, 252))", 20, "动量", "长"),
    ("hs300_mom_6m",          "沪深300·动量6月",    "hs300",   "rank(ts_delta(close, 126) / ts_std(close, 126))", 20, "动量", "长"),
    ("hs300_lowvol_60d_long", "沪深300·低波动60d(月)","hs300",  "rank(-1 * ts_std(returns, 60))",   20, "低波", "长"),
    ("csi1000_lowvol_60d_long","中证1000·低波动60d(月)","csi1000","rank(-1 * ts_std(returns, 60))", 20, "低波", "长"),
]

def annualize_all(returns_dict):
    """Compute metrics for each return series + combined portfolio."""
    results = {}
    for name, sr in returns_dict.items():
        sr = sr.dropna()
        if len(sr) < 10 or sr.std() == 0:
            results[name] = {"sharpe": 0, "ann_ret": 0, "ann_vol": 0, "mdd": 0, "n": len(sr), "calmar": 0}
            continue
        ann_ret = (1 + sr.mean()) ** 252 - 1
        ann_vol = sr.std() * math.sqrt(252)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
        cum = (1 + sr).cumprod()
        peak = cum.cummax()
        mdd = float(((cum - peak) / peak).min())
        calmar = ann_ret / abs(mdd) if mdd != 0 else 0
        # Win rate
        win_rate = (sr > 0).mean()
        results[name] = {
            "sharpe": round(sharpe, 3),
            "ann_ret_pct": round(ann_ret * 100, 2),
            "ann_vol_pct": round(ann_vol * 100, 1),
            "mdd_pct": round(mdd * 100, 2),
            "calmar": round(calmar, 2),
            "win_rate": round(win_rate, 3),
            "n_days": len(sr),
        }
    return results

def max_dd(returns):
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    return float(((cum - peak) / peak).min())

dp = DataProvider()
pool_cache = {}

all_returns = {}  # name → daily return Series

print("=" * 78)
print("  ★ 超级稳定组合 · 多池子 × 多周期 × 多风格 综合回测")
print(f"  期间: {PERIOD} ~ {END}  |  费率: {COST*100:.1f}%  |  Top-decile long-only")
print(f"  策略数: {len(STRATEGIES)}  |  涵盖3池子/3周期/4风格")
print("=" * 78)

t_start = time.time()

for sid, (key, name_cn, pool, expr, h, style, timeframe) in enumerate(STRATEGIES):
    label = f"[{timeframe}/{style}] {name_cn} (h={h})"
    
    # Load pool data (cached)
    if pool not in pool_cache:
        t0 = time.time()
        pool_cache[pool] = dp.load_price_data(pool, PERIOD, END)
        n_s = pool_cache[pool]["stock_code"].nunique()
        print(f"\n  加载 {pool}: {len(pool_cache[pool]):,} rows, {n_s} stocks [{time.time()-t0:.1f}s]")

    df = pool_cache[pool]
    t1 = time.time()

    with api_context():
        try:
            result = run_factor_backtest(
                df, expression=expr,
                n_groups=10, holding_period=h,
                cost_rate=COST,
                neutralize_industry=False,
                neutralize_cap=False,
            )
        except Exception as e:
            print(f"  ✗ {label:<32} ERROR: {str(e)[:50]} [{time.time()-t1:.1f}s]")
            continue

    sr = result.get("strategy_returns", pd.Series(dtype=float))
    if len(sr) < 10:
        print(f"  ✗ {label:<32} no returns [{time.time()-t1:.1f}s]")
        continue

    ann_ret = (1 + sr.mean()) ** 252 - 1
    ann_vol = sr.std() * math.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    mdd = max_dd(sr)
    n_stk = df["stock_code"].nunique() // 10
    grade = "A" if sharpe > 0.7 else "B" if sharpe > 0.5 else "C" if sharpe > 0.3 else "D" if sharpe > 0 else "F"

    # Store return series with a date index
    # run_factor_backtest returns returns aligned with trading dates
    dates = sorted(df["trade_date"].unique())
    ret_idx = dates[-len(sr):] if len(sr) <= len(dates) else dates
    sr.name = key
    sr.index = pd.to_datetime(ret_idx[:len(sr)])
    all_returns[key] = sr

    print(f"  {'✓' if sharpe>0 else '△'} {label:<32} S={sharpe:.3f}  ret={ann_ret*100:+5.1f}%  "
          f"vol={ann_vol*100:.0f}%  mdd={mdd*100:.0f}%  stk≈{n_stk}  [{time.time()-t1:.0f}s]  {grade}")

# ─── 日历策略（模拟） ───
# These are approximated from existing backtest results
# 月末效应 S=0.693, AR=11.40%, vol=16.5%
# 期权到期周 S=0.423, AR=5.64%, vol=13.3%
# We'll note them in summary but can't include as daily series

elapsed = time.time() - t_start
print(f"\n{'='*78}")
print(f"  各策略回测完成: {len(all_returns)}/{len(STRATEGIES)} 有效  [{elapsed:.0f}s]")
print(f"{'='*78}")

if len(all_returns) < 5:
    print("\n  ❌ 策略太少, 无法构建组合")
    sys.exit(1)

# ─── 构建组合 ───
# 对齐所有策略的日期
combined_df = pd.DataFrame(all_returns)

# Only keep dates where at least 50% of strategies have data
min_strategies = max(3, len(all_returns) // 2)
combined_df = combined_df.dropna(thresh=min_strategies)

if len(combined_df) < 20:
    print(f"\n  ❌ 对齐后只剩 {len(combined_df)} 天, 无法分析")
    sys.exit(1)

# 等权组合
combined_df["equal_weight"] = combined_df.mean(axis=1)

# 风险平价 (逆波动率)
rolling_vol = combined_df.drop(columns=["equal_weight"]).rolling(60, min_periods=20).std()
inv_vol = 1 / rolling_vol
inv_vol = inv_vol.div(inv_vol.sum(axis=1), axis=0)  # normalize
# Only compute where all weights are finite
valid = inv_vol.notna().all(axis=1)
combined_df["risk_parity"] = 0.0
combined_df.loc[valid, "risk_parity"] = (
    (combined_df.drop(columns=["equal_weight"]).loc[valid] * inv_vol.loc[valid]).sum(axis=1)
)

# ─── 评价 ───
portfolios = {
    "equal_weight": combined_df["equal_weight"],
    "risk_parity": combined_df["risk_parity"],
}

# Individual strategy metrics
print("\n  ── 各策略表现 ──")
print(f"  {'策略名':<28} {'Sharpe':<8} {'年化':<8} {'波动':<7} {'回撤':<7} {'Calmar':<7} {'胜率':<6}")
print(f"  {'─'*70}")
indiv_metrics = annualize_all(all_returns)
for key in sorted(indiv_metrics.keys(), key=lambda k: -indiv_metrics[k]["sharpe"]):
    m = indiv_metrics[key]
    name_cn = next((s[1] for s in STRATEGIES if s[0] == key), key)
    print(f"  {name_cn:<28} S={m['sharpe']:<6.3f} {m['ann_ret_pct']:+.1f}%  {m['ann_vol_pct']:.0f}%  "
          f"{m['mdd_pct']:.0f}%  {m['calmar']:<6.2f} {m['win_rate']:.0%}")

# Portfolio metrics
print(f"\n  ── 组合表现 ──")
print(f"  {'组合类型':<20} {'Sharpe':<8} {'年化':<8} {'波动':<7} {'回撤':<7} {'Calmar':<7} {'胜率':<6} {'天数':<6}")
print(f"  {'─'*70}")
for pname, psr in portfolios.items():
    m = annualize_all({pname: psr})[pname]
    label = "等权组合" if pname == "equal_weight" else "风险平价"
    print(f"  {label:<20} S={m['sharpe']:<6.3f} {m['ann_ret_pct']:+.1f}%  {m['ann_vol_pct']:.0f}%  "
          f"{m['mdd_pct']:.0f}%  {m['calmar']:<6.2f} {m['win_rate']:.0%}  {m['n_days']}")

# ─── 逐年表现 ───
print(f"\n  ── 逐年度表现（等权组合）──")
print(f"  {'年份':<8} {'收益率':<8} {'超额':<8} {'波动':<7} {'Sharpe':<8} {'最大回撤':<8}")
print(f"  {'─'*50}")
eq = combined_df["equal_weight"]
eq.index = pd.to_datetime(eq.index)
for yr in range(2019, 2026):
    yr_data = eq[eq.index.year == yr]
    if len(yr_data) < 20:
        continue
    ann = (1 + yr_data.mean()) ** 252 - 1
    vol = yr_data.std() * math.sqrt(252)
    sp = ann / vol if vol > 0 else 0
    dd = max_dd(yr_data)
    print(f"  {yr:<8} {ann*100:+6.2f}%  {'N/A':<8} {vol*100:.0f}%  {sp:<8.3f} {dd*100:.0f}%")

# ─── 保存 ───
output = {
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "n_strategies": len(STRATEGIES),
    "period": f"{PERIOD}~{END}",
    "individual": indiv_metrics,
    "portfolio": {p: annualize_all({p: psr})[p] for p, psr in portfolios.items()},
}

path = os.path.join(OUT_DIR, "mega_portfolio_results.json")
with open(path, "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2, default=str)

# Also save return series for plotting
ret_path = os.path.join(OUT_DIR, "mega_portfolio_returns.csv")
combined_df.to_csv(ret_path)

print(f"\n  ✅ 结果保存至:")
print(f"     {path}")
print(f"     {ret_path}")
print(f"  ⏱  总耗时: {elapsed:.0f}s")
print(f"{'='*78}")
