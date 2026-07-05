#!/usr/bin/env python3
"""QSearch 真实因子回测 v2 — 全CSI500 + LHB + Margin"""
import sys, os, math, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

START, END = "2020-01-01", "2025-12-31"
COST, HOLD, N_GROUPS = 0.0015, 5, 10
ROOT = os.path.dirname(os.path.abspath(__file__))

def load_universe(name="csi500_2026-06"):
    path = os.path.join(ROOT, "data", "universe", f"{name}.txt")
    codes = pd.read_csv(path, header=None, dtype=str).iloc[:,0].tolist()
    return [c.strip() for c in codes if c.strip()][:300]

def load_ohlcv(codes, start=START, end=END):
    stock_dir = os.path.join(ROOT, "data", "stocks")
    code_set = set(codes) if codes else None
    parts = []
    for fname in os.listdir(stock_dir):
        code = fname.replace("_", ".", 1).replace(".parquet", "")
        if code_set and code not in code_set:
            continue
        df = pd.read_parquet(os.path.join(stock_dir, fname))
        if "trade_date" in df.columns:
            df["trade_date"] = pd.to_datetime(df["trade_date"])
        parts.append(df)
    result = pd.concat(parts, ignore_index=True)
    return result[(result["trade_date"] >= pd.Timestamp(start)) & (result["trade_date"] <= pd.Timestamp(end))]

def load_tushare_dir(subdir, codes, start=START, end=END):
    data_dir = os.path.join(ROOT, "data", "tushare", subdir)
    code_set = set(codes) if codes else None
    parts = []
    for fname in os.listdir(data_dir):
        code = fname.replace("_", ".", 1).replace(".parquet", "")
        if code_set and code not in code_set:
            continue
        df = pd.read_parquet(os.path.join(data_dir, fname))
        if "stock_code" not in df.columns:
            df["stock_code"] = code
        if "trade_date" in df.columns:
            df["trade_date"] = pd.to_datetime(df["trade_date"])
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    result = pd.concat(parts, ignore_index=True)
    return result[(result["trade_date"] >= pd.Timestamp(start)) & (result["trade_date"] <= pd.Timestamp(end))]

def load_lhb(start=START, end=END):
    lhb_dir = os.path.join(ROOT, "data", "tushare", "lhb_detail")
    parts = []
    for fname in sorted(os.listdir(lhb_dir)):
        df = pd.read_parquet(os.path.join(lhb_dir, fname))
        parts.append(df)
    result = pd.concat(parts, ignore_index=True)
    result["stock_code"] = result["代码"].apply(lambda x: f"sh.{x}" if str(x).startswith("6") else f"sz.{x}")
    result["trade_date"] = pd.to_datetime(result["上榜日"])
    agg = result.groupby(["stock_code", "trade_date"]).agg(
        lhb_net=("龙虎榜净买额","sum"), lhb_buy=("龙虎榜买入额","sum"),
        lhb_sell=("龙虎榜卖出额","sum"), lhb_appear=("序号","count"),
    ).reset_index()
    return agg[(agg["trade_date"] >= pd.Timestamp(start)) & (agg["trade_date"] <= pd.Timestamp(end))]

def load_margin(codes, start=START, end=END):
    margin_dir = os.path.join(ROOT, "data", "tushare", "margin_detail")
    code_set = set(codes)
    parts = []
    for fname in os.listdir(margin_dir):
        code = fname.replace("_", ".", 1).replace(".parquet", "")
        if code not in code_set:
            continue
        df = pd.read_parquet(os.path.join(margin_dir, fname))
        if "stock_code" not in df.columns:
            df["stock_code"] = code
        if "trade_date" in df.columns:
            df["trade_date"] = pd.to_datetime(df["trade_date"])
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    result = pd.concat(parts, ignore_index=True)
    return result[(result["trade_date"] >= pd.Timestamp(start)) & (result["trade_date"] <= pd.Timestamp(end))]

def merge_data(df, *extra_dfs):
    for extra in extra_dfs:
        if extra.empty:
            continue
        keep = [c for c in extra.columns if c not in df.columns and c not in ("stock_code","trade_date")]
        if not keep:
            continue
        df = df.merge(extra[["stock_code","trade_date"] + keep], on=["stock_code","trade_date"], how="left")
    return df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)

def compute_factors(df):
    """计算所有因子"""
    df = df.sort_values(["stock_code","trade_date"]).copy()
    g = df.groupby("stock_code")
    df["ret"] = g["close"].pct_change()
    
    # F15: 资金流强度
    denom = df["buy_lg_vol"].fillna(0).abs() + df["sell_lg_vol"].fillna(0).abs()
    df["f15_mf"] = np.where(denom > 1, df["buy_lg_vol"].fillna(0).abs() / denom, 0.5)
    
    # F7: 52周新高
    df["f7_52w"] = g["close"].transform(lambda x: x / x.rolling(252, min_periods=60).max())
    
    # F3: 20日低波动
    df["f3_lv20"] = -g["ret"].transform(lambda x: x.rolling(20, min_periods=10).std())
    
    # F4: 60日低波动
    df["f4_lv60"] = -g["ret"].transform(lambda x: x.rolling(60, min_periods=30).std())
    
    # F10: AntiBeta - 使用更快的协方差方法
    def _beta(series):
        s = series.dropna()
        if len(s) < 10:
            return 0.0
        s = s.values
        if np.std(s) < 1e-8:
            return 0.0
        return -np.polyfit(np.arange(len(s)), s, 1)[0]
    df["f10_anti_beta"] = -g["ret"].transform(
        lambda x: x.rolling(60, min_periods=30).apply(
            lambda y: np.polyfit(np.arange(len(y)), y, 1)[0] if len(y) >= 10 and np.std(y) > 1e-8 else 0.0,
            raw=False
        )
    )
    
    # F1: 5日动量
    df["f1_mom5"] = g["close"].pct_change(5)
    df["f2_mom10"] = g["close"].pct_change(10)
    df["f_rev5"] = -df["f1_mom5"]
    df["f_rev10"] = -df["f2_mom10"]
    df["f_mf_accel"] = g["f15_mf"].diff(5)
    
    # LHB因子: 龙虎榜净买入额 (NaT → 0, 否则龙虎榜数据稀疏)
    df["f_lhb_net"] = df["lhb_net"].fillna(0)
    df["f_lhb_appear"] = df["lhb_appear"].fillna(0)
    
    # Margin因子: 融资余额日变化率
    if "rzye" in df.columns:
        df["f_margin_chg"] = g["rzye"].fillna(method="ffill").pct_change()
    
    return df

def compute_metrics(ret):
    ret = ret.dropna()
    if len(ret) < 10 or ret.std() == 0:
        return {"sharpe":0, "ann_ret_pct":0, "mdd_pct":0, "calmar":0, "win_rate":0, "n_days":len(ret)}
    ann_ret = (1 + ret.mean()) ** 252 - 1
    ann_vol = ret.std() * math.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = (1 + ret).cumprod()
    peak = cum.cummax()
    mdd = float(((cum - peak) / peak).min())
    calmar = ann_ret / abs(mdd) if mdd != 0 else 0
    return {"sharpe":round(sharpe,3), "ann_ret_pct":round(ann_ret*100,2),
            "mdd_pct":round(mdd*100,2), "calmar":round(calmar,3),
            "win_rate":round((ret>0).mean(),3), "n_days":len(ret)}

def group_backtest(df, factor_col, n_groups=10, hold=5, cost=COST):
    work = df.dropna(subset=[factor_col]).copy()
    if len(work) < 100:
        return {"error": f"数据不足"}
    all_dates = sorted(work["trade_date"].unique())
    rebal_dates = all_dates[::hold]
    daily_rets = {}
    for i in range(len(rebal_dates)-1):
        rd, nr = rebal_dates[i], rebal_dates[i+1]
        day_data = work[work["trade_date"] == rd].copy()
        if len(day_data) < n_groups:
            continue
        day_data = day_data.sort_values(factor_col, ascending=False)
        grp_size = len(day_data) // n_groups
        if grp_size == 0:
            continue
        top_codes = set(day_data.head(grp_size)["stock_code"])
        hold_dates = [d for d in all_dates if rd < d <= nr]
        for hd in hold_dates:
            held = work[(work["trade_date"] == hd) & (work["stock_code"].isin(top_codes))]
            if len(held) > 0:
                daily_rets[hd] = held["ret"].mean()
    if not daily_rets:
        return {"error": "无持仓"}
    ret_series = pd.Series(daily_rets).sort_index() - (1.0/hold) * cost
    return {"returns": ret_series, "metrics": compute_metrics(ret_series)}

def main():
    t_start = time.time()
    print(f"QSearch 真实回测 v2 | {START}~{END} | CSI500")
    
    # 加载数据
    universe = load_universe()[:300]
    print(f"[1] CSI500 ({len(universe)} stocks)")
    ohlcv = load_ohlcv(universe); print(f"  OHLCV: {len(ohlcv):,}行")
    mf = load_tushare_dir("moneyflow", universe); print(f"  MoneyFlow: {len(mf):,}行")
    db = load_tushare_dir("daily_basic", universe); print(f"  DailyBasic: {len(db):,}行")
    lhb = load_lhb(); print(f"  LHB: {len(lhb):,}行, {lhb['stock_code'].nunique()} only stocks")
    margin = load_margin(universe[:100]); print(f"  Margin: {len(margin):,}行")
    
    df = merge_data(ohlcv, mf, db, lhb, margin)
    print(f"[2] 合并: {len(df):,}行, {df['stock_code'].nunique()}股, {len(df.columns)}列")
    
    df = compute_factors(df)
    print(f"[3] 因子计算完成")
    
    # 单因子回测
    factors = [
        ("F15 资金流强度", "f15_mf"), ("F7 52周新高", "f7_52w"),
        ("F3 20日低波动", "f3_lv20"), ("F4 60日低波动", "f4_lv60"),
        ("F10 AntiBeta", "f10_anti_beta"), ("F1 5日动量", "f1_mom5"),
        ("F2 10日动量", "f2_mom10"), ("REV5 5日反转", "f_rev5"),
        ("REV10 10日反转", "f_rev10"), ("MF加速", "f_mf_accel"),
        ("LHB净买额", "f_lhb_net"), ("LHB上榜次数", "f_lhb_appear"),
    ]
    if "f_margin_chg" in df.columns:
        factors.append(("Margin余额变化", "f_margin_chg"))
    
    results = {}; all_returns = {}
    for name, col in factors:
        r = group_backtest(df, col, N_GROUPS, HOLD, COST)
        if "error" in r:
            print(f"  ✗ {name:<16} {r['error']}")
        else:
            m = r["metrics"]
            results[name] = m
            all_returns[name] = r["returns"]
            print(f"  ✓ {name:<16} S={m['sharpe']:<7.3f} 年化={m['ann_ret_pct']:+6.1f}%  "
                  f"回撤={m['mdd_pct']:>5.1f}%  Calmar={m['calmar']:<6.3f}  胜率={m['win_rate']:.0%}")
    
    # 组合策略
    combos = {
        "S5(等权动量低波)": {"F15 资金流强度":0.2, "F7 52周新高":0.2, "F3 20日低波动":0.2, "F1 5日动量":0.2, "F2 10日动量":0.2},
        "M6(积极Alpha真实MF)": {"F15 资金流强度":0.3, "F7 52周新高":0.3, "MF加速":0.2, "F10 AntiBeta":0.2},
        "HYBRID(动量+反转+低波)": {"F15 资金流强度":0.4, "REV5 5日反转":0.3, "F3 20日低波动":0.3},
        "MF+LHB(资金流+龙虎榜)": {"F15 资金流强度":0.35, "F7 52周新高":0.25, "LHB净买额":0.15, "F10 AntiBeta":0.25},
    }
    
    for cname, factors_w in combos.items():
        valid = {k: v for k, v in factors_w.items() if k in all_returns}
        if len(valid) >= 2:
            w_sum = sum(valid.values())
            valid = {k: v/w_sum for k, v in valid.items()}
            sr = pd.DataFrame({k: all_returns[k] for k in valid}).fillna(0)
            combined = sum(sr[k] * valid[k] for k in valid)
            m = compute_metrics(combined)
            results[cname] = m
            print(f"  ✓ {cname:<20} S={m['sharpe']:<7.3f} 年化={m['ann_ret_pct']:+6.1f}%  "
                  f"回撤={m['mdd_pct']:>5.1f}%  Calmar={m['calmar']:<6.3f}  胜率={m['win_rate']:.0%}")
    
    # 高胜率集中：F15 Top 5% 和 LHB净买入Top 5%
    for conc_name, conc_col in [("CONC F15 Top5%", "f15_mf"), ("CONC LHB Top5%", "f_lhb_net")]:
        r = group_backtest(df, conc_col, n_groups=20, hold=HOLD, cost=COST)
        if "error" not in r:
            m = r["metrics"]
            results[conc_name] = m
            print(f"  ✓ {conc_name:<20} S={m['sharpe']:<7.3f} 年化={m['ann_ret_pct']:+6.1f}%  "
                  f"回撤={m['mdd_pct']:>5.1f}%  Calmar={m['calmar']:<6.3f}  胜率={m['win_rate']:.0%}")
    
    # 报告
    print(f"\n{'='*75}")
    print(f"  最终排名")
    print(f"{'='*75}")
    print(f"  {'排名':<4} {'策略':<22} {'Sharpe':<7} {'年化%':<7} {'回撤%':<7} {'Calmar':<7} {'胜率':<5}")
    print(f"  {'─'*60}")
    for i, (n, m) in enumerate(sorted(results.items(), key=lambda x: -x[1]["sharpe"]), 1):
        print(f"  {i:<3} {n:<22} S={m['sharpe']:<6.3f} {m['ann_ret_pct']:+5.1f}%  "
              f"{m['mdd_pct']:>5.1f}%  {m['calmar']:<6.3f} {m['win_rate']:.0%}")
    
    print(f"\n  耗时: {time.time()-t_start:.0f}s")

if __name__ == "__main__":
    main()
