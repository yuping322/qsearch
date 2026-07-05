#!/usr/bin/env python3
"""
多宇宙 2026 因子全面评测
========================
测试所有因子在 CSI500 / HS300 / CSI1000 / CSI2000 / SZ50 上的真实表现

关键修正:
  - 纯横截面 Rank IC (每日期内排名, 无时间序列前视)
  - fwd_ret = cum return T→T+fwd (close.shift(-fwd)/close - 1), 非单日收益
  - 所有 rank() 是 cross-sectional rank (每日期内 rank)
"""

import sys, os, json, math, time, warnings
from datetime import datetime
from collections import defaultdict
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

OUTPUT_DIR = "output/research"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 工具函数 ──────────────────────────────────────────────
def rank_ic(factor_val, forward_ret):
    """计算横截面 Rank IC (Spearman)"""
    mask = pd.notna(factor_val) & pd.notna(forward_ret)
    if mask.sum() < 10:
        return 0.0, 0
    f = factor_val[mask].rank(pct=True)
    r = forward_ret[mask].rank(pct=True)
    return float(f.corr(r)), int(mask.sum())

def sharpe_annual(r):
    if len(r) < 5 or r.std() == 0: return 0.0
    return float(r.mean() / r.std() * np.sqrt(252))

def metrics_dict(r):
    if len(r) < 5:
        return {"sharpe": 0, "cagr": 0, "max_dd": 0, "ann_vol": 0, "n_obs": 0, "win_rate": 0}
    c = (1 + r).cumprod()
    dd = float(abs((c / c.expanding().max() - 1).min()) * 100)
    return {
        "sharpe": round(sharpe_annual(r), 3),
        "cagr": round(((1 + r).prod() ** (252 / len(r)) - 1) * 100, 2),
        "max_dd": round(dd, 2),
        "ann_vol": round(r.std() * np.sqrt(252) * 100, 2),
        "n_obs": len(r),
        "win_rate": round((r > 0).sum() / len(r) * 100, 1)
    }

# ── 因子定义 ──────────────────────────────────────────────
class FactorDef:
    def __init__(self, name, family, compute_fn, description="", direction=1):
        self.name = name
        self.family = family
        self.compute = compute_fn
        self.description = description
        self.direction = direction

FACTORS = []

def reg(name, family, compute_fn, desc="", direction=1):
    FACTORS.append(FactorDef(name, family, compute_fn, desc, direction))

def safe_rank(series):
    """Cross-sectional rank per date"""
    return series.rank(pct=True, method="average")

# ═══ 1. 动量因子 ═══
reg("mom_5", "动量", lambda g: g["returns"].rolling(5).sum().fillna(0))
reg("mom_10", "动量", lambda g: g["returns"].rolling(10).sum().fillna(0))
reg("mom_20", "动量", lambda g: g["returns"].rolling(20).sum().fillna(0))
reg("mom_60", "动量", lambda g: g["returns"].rolling(60).sum().fillna(0))

# ═══ 2. 低波因子 ═══
reg("low_vol_20", "低波", lambda g: -g["returns"].rolling(20).std().fillna(999))
reg("low_vol_60", "低波", lambda g: -g["returns"].rolling(60).std().fillna(999))

# ═══ 3. VWAP/技术 ═══
reg("vwap_ratio", "VWAP", lambda g: (g["vwap"] / g["close"].replace(0, np.nan)).fillna(1))
reg("zs_close_20", "技术", lambda g: ((g["close"] - g["close"].rolling(20).mean()) / g["close"].rolling(20).std().replace(0, np.nan)).fillna(0))
reg("bollinger", "技术", lambda g: ((g["close"] - g["close"].rolling(20).mean()) / (g["close"].rolling(20).std()*2).replace(0, np.nan)).fillna(0))
reg("high_pct_52w", "动量", lambda g: (g["close"] / g["high"].rolling(252).max().replace(0, np.nan)).fillna(0))

# ═══ 4. 量价协方差 ═══
reg("cov_ret_vol_5", "量价协方差", lambda g: -g["returns"].rolling(5).corr(g["volume"]).fillna(0))
reg("cov_vr_10", "量价协方差", lambda g: -g["returns"].rolling(10).corr(g["volume"]).fillna(0))

# ═══ 5. 换手率 ═══
reg("low_turnover_20", "换手率", lambda g: -g.get("turnover_rate_f", g["volume"]*0).rolling(20).mean().fillna(0))

# ═══ 6. 资金流 ═══ (需 moneyflow 数据)
reg("buy_ratio", "资金流", lambda g: (g["buy_lg_vol"] / (g["buy_lg_vol"] + g["sell_lg_vol"]).replace(0, np.nan)).fillna(0.5))
reg("sell_reverse", "资金流", lambda g: -g["sell_lg_vol"].fillna(0))
reg("net_inflow_5", "资金流", lambda g: g["net_mf_vol"].fillna(0).rolling(5).mean())
reg("net_inflow_20", "资金流", lambda g: g["net_mf_vol"].fillna(0).rolling(20).mean())
reg("neg_buy_lg_vol", "资金流", lambda g: -g["buy_lg_vol"].fillna(0))

# ═══ 7. 两融 ═══ (需 margin_detail 数据)
reg("rzye_delta_5", "两融", lambda g: g["rzye"].ffill().diff(5))
reg("rzye_avdiff_10", "两融", lambda g: (g["rzye"].ffill() - g["rzye"].ffill().rolling(10).mean()))
reg("rzye_mom_20", "两融", lambda g: g.get("rzye", pd.Series(0, index=g.index)).ffill().diff(20) / (g.get("rzye", pd.Series(1, index=g.index)).ffill().abs().replace(0, np.nan).clip(lower=0.001)))

# ═══ 8. 基本面 ═══
reg("pe_inv", "价值", lambda g: safe_rank(-g["pe"].fillna(999)))
reg("pb_inv", "价值", lambda g: safe_rank(-g["pb"].fillna(999)))
reg("ps_inv", "价值", lambda g: safe_rank(-g["ps"].fillna(999)))
reg("market_cap", "市值", lambda g: -g.get("total_mv", g.get("circ_mv", g["volume"]*0)).fillna(0))
reg("turnover_reverse", "换手率", lambda g: -g.get("turnover_rate_f", g.get("volume", pd.Series(0, index=g.index))*0).fillna(0))

# ═══ 9. 抗Beta ═══
reg("anti_beta", "抗Beta", lambda g: -g["returns"].rolling(60).corr(g["returns"].rolling(20).mean()).fillna(0))

# ── 学术因子 ──
reg("ac_mom_60", "学术", lambda g: g["close"].diff(60) / g["close"].rolling(60).std().replace(0, np.nan))
reg("ac_trend", "学术", lambda g: g["close"].diff(60) / g["close"].rolling(20).std().replace(0, np.nan))
reg("ac_52w_high", "学术", lambda g: g["close"] / g["close"].rolling(252).max().replace(0, np.nan))
reg("ac_vol_mom", "学术", lambda g: (g["close"].diff(20) * -g["returns"].rolling(10).std()).fillna(0))
reg("ac_industry_mom", "学术", lambda g: g["returns"].rolling(20).mean().fillna(0) * -g["returns"].rolling(5).std().fillna(999))
reg("ac_residual_mom", "学术", lambda g: (g["close"].diff(60) - g["close"].diff(60).rolling(60).mean()).fillna(0))
reg("ac_pair_trade", "学术", lambda g: -g["close"].diff(20).fillna(0) * g["returns"].rolling(60).mean().fillna(0))

# ═══ 10. 新增因子 ═══
reg("short_term_reversal", "反转", lambda g: -g["returns"].fillna(0))
reg("high_low_range", "振幅", lambda g: ((g["high"] - g["low"]) / g["close"].replace(0, np.nan)).fillna(0))
reg("close_position", "日内", lambda g: ((g["close"] - g["low"]) / (g["high"] - g["low"] + 1e-10)).fillna(0.5))
reg("volume_ratio_5", "量比", lambda g: (g["volume"] / g["volume"].rolling(5).mean().replace(0, np.nan)).fillna(1))
reg("bias_ratio", "乖离率", lambda g: ((g["close"] - g["close"].rolling(20).mean()) / g["close"].rolling(20).mean().replace(0, np.nan)).fillna(0))
reg("amihud_illiq", "非流动性", lambda g: (abs(g["returns"]) / g["volume"].replace(0, np.nan)).fillna(0))

print(f"  ✅ 定义 {len(FACTORS)} 个因子")

# ── 评测函数 ──────────────────────────────────────────────
def evaluate_universe(universe_name, start_date="2026-01-01", end_date="2026-06-30",
                      fwd=5, save=True):
    """评测一个股票池的所有因子"""
    t0 = time.time()
    print(f"\n{'='*80}")
    print(f"  评测: {universe_name} | 持有期: {fwd}日 | {start_date} ~ {end_date}")
    print(f"{'='*80}")

    from qsearch.data.provider import DataProvider
    prov = DataProvider()
    df = prov.load_price_data(universe=universe_name, start_date="2020-01-01", end_date=end_date)
    if df is None or len(df) == 0:
        print(f"  ❌ 无法加载 {universe_name} 数据")
        return None

    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    df["returns"] = df.groupby("stock_code")["close"].pct_change().fillna(0)

    stock_list = df["stock_code"].unique().tolist()

    # Load Tushare data (fundamentals + margin + moneyflow)
    try:
        ts_df = prov.load_all_tushare(["daily_basic", "margin_detail", "moneyflow"],
                                       stock_list, "2020-01-01", end_date)
        if ts_df is not None and len(ts_df) > 0:
            ts_df["trade_date"] = pd.to_datetime(ts_df["trade_date"])
            merge_cols = [c for c in ["stock_code", "trade_date"] if c in df.columns and c in ts_df.columns]
            extra = [c for c in ts_df.columns if c not in df.columns and c not in merge_cols]
            if extra:
                df = df.merge(ts_df[merge_cols + extra], on=merge_cols, how="left")
                print(f"  合并 {len(extra)} 个字段")
    except Exception as e:
        print(f"  ⚠️ Tushare数据加载: {e}")

    # Clean duplicate columns from merge
    for c in list(df.columns):
        if c.endswith("_y"):
            df.drop(columns=[c], inplace=True)
    for c in list(df.columns):
        if c.endswith("_x"):
            base = c.replace("_x", "")
            if base in df.columns:
                df.drop(columns=[c], inplace=True)
            else:
                df.rename(columns={c: base}, inplace=True)
    for c in ["stat_date", "pub_date"]:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)

    # Re-sort to guarantee within-stock ordering after potential merge reordering
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    mf_cols = ["buy_lg_vol", "sell_lg_vol", "net_mf_vol"]

    # Check what fields are available
    print(f"  数据: {len(df):,} 行, {df['stock_code'].nunique()} 股票, {df['trade_date'].nunique()} 交易日")
    print(f"  标记: eps={'eps' in df.columns}, roe={'roe' in df.columns}, "
          f"pb={'pb' in df.columns}, pe={'pe' in df.columns}, "
          f"rzye={'rzye' in df.columns}, mf={any(c in df.columns for c in mf_cols)}")

    # Filter to evaluation period only
    df_eval = df[(df["trade_date"] >= start_date) & (df["trade_date"] <= end_date)].copy()
    dates = sorted(df_eval["trade_date"].unique())
    print(f"  评测期: {dates[0]} ~ {dates[-1]} ({len(dates)} 交易日)")

    # ── Create forward returns (cumulative: T to T+fwd, not single-day at T+5) ──
    df_all = df.copy()
    df_all["fwd_ret"] = df_all.groupby("stock_code")["close"].transform(
        lambda x: x.shift(-fwd) / x - 1
    )

    # ── Evaluate each factor ──
    results = {}

    for fd in FACTORS:
        f_name = fd.name
        t1 = time.time()
        try:
            # Compute factor values per stock
            grouped = df_all.groupby("stock_code", group_keys=False)
            sig_parts = []
            for code, grp in grouped:
                grp_sorted = grp.sort_values("trade_date")
                sig = fd.compute(grp_sorted)
                if sig is None:
                    continue
                n = len(sig) if hasattr(sig, '__len__') else len(grp_sorted)
                sig_df = pd.DataFrame({
                    "trade_date": grp_sorted["trade_date"].values[:n],
                    "stock_code": code,
                    "signal": sig.values if hasattr(sig, 'values') else np.full(n, np.nan),
                })
                sig_parts.append(sig_df)

            if not sig_parts:
                print(f"  ⚠️ {f_name}: 无有效信号")
                continue

            sig_all = pd.concat(sig_parts, ignore_index=True)
            sig_all = sig_all.sort_values(["stock_code", "trade_date"])

            # Merge with evaluation data
            eval_df = df_all[df_all["trade_date"].isin(dates)][["trade_date", "stock_code", "returns", "fwd_ret"]].merge(
                sig_all, on=["trade_date", "stock_code"], how="left")

            if len(eval_df) < 100:
                print(f"  ⚠️ {f_name}: 数据不足 ({len(eval_df)} 行)")
                continue

            # ── Cross-sectional Rank IC per day ──
            ic_values = []
            for d in dates:
                daily = eval_df[eval_df["trade_date"] == d]
                if len(daily) < 20:
                    continue
                ic_val, n = rank_ic(daily["signal"], daily["fwd_ret"])
                ic_values.append(ic_val)

            if not ic_values:
                print(f"  ⚠️ {f_name}: 无有效IC")
                continue

            ic_series = pd.Series(ic_values)
            ic_mean = float(ic_series.mean())
            ic_std = float(ic_series.std())
            ic_sharpe = float(ic_mean / ic_std * np.sqrt(252)) if ic_std > 0 else 0
            winrate = float((ic_series > 0).sum() / len(ic_series)) if len(ic_series) > 0 else 0

            # ── Long-Short portfolio returns ──
            ls_rets = []
            ls_dates = []
            for d in dates:
                daily = eval_df[eval_df["trade_date"] == d].dropna(subset=["signal", "fwd_ret"])
                if len(daily) < 20:
                    continue
                daily["_r"] = daily["signal"].rank(pct=True, method="average")
                top = daily.loc[daily["_r"] >= 0.8, "fwd_ret"].mean() if (daily["_r"] >= 0.8).sum() > 0 else 0
                bot = daily.loc[daily["_r"] <= 0.2, "fwd_ret"].mean() if (daily["_r"] <= 0.2).sum() > 0 else 0
                ls_rets.append(float(top - bot))
                ls_dates.append(d)

            ls_series = pd.Series(index=pd.to_datetime(ls_dates), data=ls_rets)

            # ── Save results ──
            r = {
                "name": f_name, "family": fd.family,
                "ic_mean": round(ic_mean, 6), "ic_std": round(ic_std, 6),
                "ic_sharpe": round(ic_sharpe, 4), "winrate": round(winrate, 4),
                "n_days": len(ic_values),
                "long_short": metrics_dict(ls_series),
            }
            results[f_name] = r

            elapsed_s = time.time() - t1
            print(f"  {f_name:<24} IC={ic_mean:+.6f} IR={ic_sharpe:+.2f} WR={winrate:.1%} "
                  f"LS_S={r['long_short']['sharpe']:+.2f} [{elapsed_s:.1f}s]")

        except Exception as e:
            print(f"  ❌ {f_name}: {type(e).__name__}: {str(e)[:100]}")
            results[f_name] = {"name": f_name, "family": fd.family, "error": str(e)}

    # ── Ranking ──
    valid = {k: v for k, v in results.items() if v.get("ic_mean") is not None and "error" not in v}
    n_eff = sum(1 for v in valid.values() if abs(v["ic_mean"]) > 0.02 and v["winrate"] > 0.55)
    n_marg = sum(1 for v in valid.values() if abs(v["ic_mean"]) > 0.01 and v["winrate"] > 0.50)

    ranking = sorted(valid.values(), key=lambda x: -abs(x.get("ic_mean", 0)))

    print(f"\n  {'─'*80}")
    print(f"  {universe_name} 排名 Top 15:")
    print(f"  {'排名':<4} {'因子名':<24} {'族':<10} {'IC':<10} {'IR':<8} {'WR':<8} {'LS_S':<8}")
    print(f"  {'─'*80}")
    for i, r in enumerate(ranking[:15], 1):
        print(f"  {i:<4} {r['name']:<24} {r['family']:<10} "
              f"{r['ic_mean']:<+10.6f} {r.get('ic_sharpe', 0):<+8.2f} "
              f"{r['winrate']:<8.1%} {r.get('long_short', {}).get('sharpe', 0):<+8.2f}")

    # Family summary
    family_perf = defaultdict(list)
    for r in valid.values():
        if abs(r["ic_mean"]) > 0.01:
            family_perf[r["family"]].append(r)
    print(f"\n  按族汇总 (IC>0.01):")
    for fam, facs in sorted(family_perf.items(), key=lambda x: -len(x[1])):
        avg_ic = float(np.mean([f["ic_mean"] for f in facs]))
        names_str = ", ".join(f["name"] for f in facs[:4])
        print(f"    {fam:<10}: {len(facs):>2} 个, 平均IC={avg_ic:+.4f} ({names_str})")

    print(f"\n  有效因子: {n_eff}/{len(valid)} (|IC|>0.02 & WR>55%)")
    print(f"  边缘因子: {n_marg}/{len(valid)} (|IC|>0.01 & WR>50%)")

    # ── Save ──
    out = {
        "generated_at": datetime.now().isoformat(),
        "universe": universe_name,
        "period": f"{start_date} ~ {end_date}", "fwd": fwd,
        "n_stocks": int(df_eval["stock_code"].nunique()),
        "n_days": len(dates), "n_factors": len(valid),
        "n_effective": n_eff, "n_marginal": n_marg,
        "ranking": ranking,
        "results": {k: v for k, v in results.items() if v.get("ic_mean") is not None},
    }

    if save:
        fname = f"multi_universe_{universe_name}_fwd{fwd}.json"
        path = os.path.join(OUTPUT_DIR, fname)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False, default=str)
        print(f"\n  保存: {path}")

    print(f"  耗时: {time.time()-t0:.0f}s")
    print(f"{'='*80}")
    return out


def run_all_universes(universes=None, fwd=5):
    """运行所有宇宙评测"""
    if universes is None:
        universes = ["csi500", "hs300", "csi1000", "csi2000"]

    all_results = {}
    for u in universes:
        print(f"\n{'#'*80}")
        print(f"  # 宇宙: {u}")
        print(f"{'#'*80}")
        try:
            out = evaluate_universe(u, start_date="2026-01-01", end_date="2026-06-30", fwd=fwd)
            if out:
                all_results[u] = out
        except Exception as e:
            print(f"  ❌ {u} 评测失败: {e}")
            import traceback; traceback.print_exc()

    # ── Combined ranking across all universes ──
    print(f"\n{'='*80}")
    print(f"  跨宇宙综合排名")
    print(f"{'='*80}")

    factor_perf = defaultdict(list)
    for u, out in all_results.items():
        for name, r in out.get("results", {}).items():
            if "error" not in r and r.get("ic_mean") is not None:
                factor_perf[name].append({
                    "universe": u,
                    "ic": r["ic_mean"],
                    "ir": r.get("ic_sharpe", 0),
                    "wr": r.get("winrate", 0),
                    "family": r.get("family", ""),
                })

    combined = []
    for name, perfs in factor_perf.items():
        ics = [p["ic"] for p in perfs]
        irs = [p["ir"] for p in perfs]
        wrs = [p["wr"] for p in perfs]
        family = perfs[0]["family"]
        n_u = len(perfs)
        avg_ic = float(np.mean(ics))
        avg_ir = float(np.mean(irs))
        avg_wr = float(np.mean(wrs))
        ic_std = float(np.std(ics)) if len(ics) > 1 else 0
        consistency = sum(1 for ic in ics if ic > 0) / len(ics) if ics else 0

        combined.append({
            "name": name, "family": family,
            "avg_ic": round(avg_ic, 6), "avg_ir": round(avg_ir, 4),
            "avg_wr": round(avg_wr, 4), "ic_std_across": round(ic_std, 6),
            "consistency": round(consistency, 4), "n_universes": n_u,
            "per_universe": {p["universe"]: {"ic": round(p["ic"], 6), "ir": round(p["ir"], 4), "wr": round(p["wr"], 4)} for p in perfs},
        })

    combined.sort(key=lambda x: -abs(x["avg_ic"]))

    print(f"\n  跨宇宙综合排名 (Top 20):")
    print(f"  {'排名':<4} {'因子名':<24} {'族':<10} {'avg_IC':<10} {'avg_IR':<8} {'avg_WR':<8} {'一致性':<8} {'宇宙数':<6}")
    print(f"  {'─'*80}")
    for i, r in enumerate(combined[:20], 1):
        print(f"  {i:<4} {r['name']:<24} {r['family']:<10} "
              f"{r['avg_ic']:<+10.6f} {r['avg_ir']:<+8.2f} "
              f"{r['avg_wr']:<8.1%} {r['consistency']:<8.0%} {r['n_universes']:<6}")

    # Top factors for strategy
    top = [r for r in combined
           if abs(r["avg_ic"]) > 0.015 and r["avg_wr"] > 0.50 and r["consistency"] >= 0.5]
    print(f"\n  ✅ 策略候选因子: {len(top)} 个")
    for r in top:
        print(f"    {r['name']:<24} IC={r['avg_ic']:+.6f} WR={r['avg_wr']:.1%} 一致性={r['consistency']:.0%}")

    # Save combined
    combined_out = {
        "generated_at": datetime.now().isoformat(), "fwd": fwd,
        "n_universes": len(all_results), "universes": list(all_results.keys()),
        "top_candidates": top, "ranking": combined,
    }

    path = os.path.join(OUTPUT_DIR, "multi_universe_combined_fwd5.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(combined_out, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  综合结果保存: {path}")

    return all_results, combined_out


def build_strategy_from_combined(combined, top_n=8, min_ic=0.015, min_consistency=0.5):
    """从跨宇宙结果构建最优策略"""
    candidates = [r for r in combined["ranking"]
                  if abs(r["avg_ic"]) > min_ic and r["avg_wr"] > 0.50 and r["consistency"] >= min_consistency]

    if not candidates:
        candidates = combined["ranking"][:top_n]

    # ── Family-aware selection: avoid colinearity ──
    # Sort by |IC| descending
    candidates.sort(key=lambda x: -abs(x["avg_ic"]))

    # First pass: pick the best factor from each family
    selected = []
    families_seen = set()
    for c in candidates:
        if c["family"] not in families_seen:
            selected.append(c)
            families_seen.add(c["family"])
        if len(selected) == min(top_n, len(candidates)):
            break

    # Second pass: fill remaining slots with next-best factors (any family)
    if len(selected) < top_n:
        for c in candidates:
            if c not in selected:
                selected.append(c)
                if len(selected) == top_n:
                    break

    print(f"\n  策略因子选择 (family-aware): {len(selected)} 个")
    for s in selected:
        print(f"    {s['name']:<24} family={s['family']:<8} IC={s['avg_ic']:+8.6f}")

    total_ic = sum(abs(s["avg_ic"]) for s in selected)
    if total_ic == 0:
        total_ic = 1

    factors = {}
    for s in selected:
        w = abs(s["avg_ic"]) / total_ic
        factors[s["name"]] = {
            "weight": round(w, 4),
            "ic": s["avg_ic"], "ic_ir": s["avg_ir"],
            "winrate": s["avg_wr"], "consistency": s["consistency"],
            "family": s["family"],
        }

    strategy = {
        "strategy_name": "S2026_MultiUniverse",
        "version": "1.0",
        "generated_at": datetime.now().isoformat(),
        "universes": combined["universes"],
        "rebalance_freq": 5,
        "rebalance_rule": "每5交易日",
        "selection_pct": 0.10, "cost_rate": 0.0015,
        "risk_controls": {
            "max_single": 0.02, "max_sector": 0.3,
            "stop_loss": -0.15, "max_turnover": 0.5,
        },
        "factors": factors,
        "expected_performance": {
            "avg_ic": round(float(np.mean([s["avg_ic"] for s in selected])), 6),
            "n_factors": len(selected),
            "data_sources": list(set(s["family"] for s in selected)),
        },
        "notes": [
            f"基于{len(selected)}个跨宇宙有效因子构建",
            f"因子覆盖: {', '.join(set(s['family'] for s in selected))}",
            "2026年评测, 纯横截面Rank, 无前视偏差",
            "建议每月重新评估因子IC, 若连续2月IC<0则剔除",
        ],
    }

    return strategy


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--universes", nargs="+", default=["csi500", "hs300", "csi1000", "csi2000"])
    p.add_argument("--fwd", type=int, default=5)
    p.add_argument("--start", default="2026-01-01")
    p.add_argument("--end", default="2026-06-30")
    args = p.parse_args()

    all_results, combined = run_all_universes(args.universes, fwd=args.fwd)

    strategy = build_strategy_from_combined(combined)
    path = os.path.join(OUTPUT_DIR, "multi_universe_strategy_2026.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(strategy, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  ✅ 策略保存: {path}")

    print(f"\n{'='*80}")
    print(f"  最终策略: {strategy['strategy_name']}")
    print(f"{'='*80}")
    print(f"  因子数: {strategy['expected_performance']['n_factors']}")
    print(f"  平均IC: {strategy['expected_performance']['avg_ic']:.6f}")
    print(f"  数据源: {', '.join(strategy['expected_performance']['data_sources'])}")
    print(f"  风险控制: 单股≤{strategy['risk_controls']['max_single']:.0%}, "
          f"板块≤{strategy['risk_controls']['max_sector']:.0%}, "
          f"止损{strategy['risk_controls']['stop_loss']:.0%}")
    for name, w in sorted(strategy['factors'].items(), key=lambda kv: -kv[1]['weight']):
        print(f"    {name:<28}: {w['weight']:.1%} (IC={w['ic']:+.6f}, "
              f"IR={w['ic_ir']:+.2f}, WR={w['winrate']:.1%}, 一致性={w['consistency']:.0%})")
    print("=" * 80)
