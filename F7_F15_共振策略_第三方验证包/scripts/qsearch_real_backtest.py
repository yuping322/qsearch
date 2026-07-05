#!/usr/bin/env python3
"""
QSearch 真实因子回测 v1 — 使用本地缓存的真实A股数据
"""
import sys, os, math, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

# ─── 回测参数 ───
START, END = "2020-01-01", "2025-12-31"
COST, HOLD, N_GROUPS = 0.0015, 5, 10
ROOT = os.path.dirname(os.path.abspath(__file__))

def load_universe(name="csi500_2026-06"):
    """从universe目录加载股票池 (sh.600000格式)"""
    path = os.path.join(ROOT, "data", "universe", f"{name}.txt")
    if not os.path.exists(path):
        return None
    codes = pd.read_csv(path, header=None, dtype=str).iloc[:, 0].tolist()
    return [c.strip() for c in codes if c.strip()]

def code_to_filename(code):
    """sh.600000 -> sh_600000.parquet"""
    return code.replace(".", "_") + ".parquet"

def load_ohlcv(codes, start=START, end=END):
    """加载OHLCV日线数据"""
    stock_dir = os.path.join(ROOT, "data", "stocks")
    code_set = set(codes) if codes else None
    parts = []
    for fname in os.listdir(stock_dir):
        if code_set:
            code = fname.replace("_", ".", 1).replace(".parquet", "")
            if code not in code_set:
                continue
        df = pd.read_parquet(os.path.join(stock_dir, fname))
        if "trade_date" in df.columns:
            df["trade_date"] = pd.to_datetime(df["trade_date"])
        parts.append(df)
    result = pd.concat(parts, ignore_index=True)
    result = result[(result["trade_date"] >= pd.Timestamp(start)) &
                    (result["trade_date"] <= pd.Timestamp(end))]
    return result

def load_tushare_dir(subdir, codes, start=START, end=END):
    """从tushare子目录加载数据"""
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
    result = result[(result["trade_date"] >= pd.Timestamp(start)) &
                    (result["trade_date"] <= pd.Timestamp(end))]
    return result

def merge_data(ohlcv, *extra_dfs):
    """合并多个数据源"""
    df = ohlcv.copy()
    for extra in extra_dfs:
        if extra.empty:
            continue
        # Only keep columns not already in df, plus merge keys
        keep = [c for c in extra.columns 
                if c not in df.columns and c not in ("stock_code", "trade_date")]
        if not keep:
            continue
        merge_df = extra[["stock_code", "trade_date"] + keep].copy()
        # Ensure no duplicate column labels
        merge_df.columns = merge_df.columns.astype(str)
        df = df.merge(merge_df, on=["stock_code","trade_date"], how="left")
    return df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)

def compute_factors(df):
    """计算所有因子"""
    df = df.sort_values(["stock_code","trade_date"]).copy()
    df["ret"] = df.groupby("stock_code")["close"].pct_change()
    
    for code in ["sz.000001"]:  # remove old stock_code column if present
        pass
    
    # F15: 资金流强度 — 大单买入占比
    denom = df["buy_lg_vol"].fillna(0).abs() + df["sell_lg_vol"].fillna(0).abs()
    df["f15_mf"] = np.where(denom > 1, df["buy_lg_vol"].fillna(0).abs() / denom, 0.5)
    
    # F7: 52周新高
    g = df.groupby("stock_code")
    df["f7_52w"] = g["close"].transform(lambda x: x / x.rolling(252, min_periods=60).max())
    
    # F3: 20日低波动
    df["f3_lv20"] = -g["ret"].transform(lambda x: x.rolling(20, min_periods=10).std())
    
    # F4: 60日低波动
    df["f4_lv60"] = -g["ret"].transform(lambda x: x.rolling(60, min_periods=30).std())
    
    # F10: AntiBeta (低Beta=抗跌)
    def _trend_beta(series):
        arr = series.values
        if len(arr) < 10 or np.std(arr) < 1e-8:
            return 0.0
        return np.polyfit(np.arange(len(arr)), arr, 1)[0]
    
    df["f10_anti_beta"] = -g["ret"].transform(
        lambda x: x.rolling(60, min_periods=30).apply(_trend_beta, raw=False)
    )
    
    # F1: 5日动量
    df["f1_mom5"] = g["close"].pct_change(5)
    
    # F2: 10日动量
    df["f2_mom10"] = g["close"].pct_change(10)
    
    # REV5: 5日反转 (做多近5日跌的多的)
    df["f_rev5"] = -df["f1_mom5"]
    
    # REV10: 10日反转
    df["f_rev10"] = -df["f2_mom10"]
    
    # MF加速: 资金流5日变化
    df["f_mf_accel"] = g["f15_mf"].diff(5)
    
    return df

def compute_metrics(ret):
    ret = ret.dropna()
    if len(ret) < 10 or ret.std() == 0:
        return {"sharpe":0, "ann_ret_pct":0, "ann_vol_pct":0, "mdd_pct":0, "calmar":0, "win_rate":0, "n_days":len(ret)}
    ann_ret = (1 + ret.mean()) ** 252 - 1
    ann_vol = ret.std() * math.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = (1 + ret).cumprod()
    peak = cum.cummax()
    mdd = float(((cum - peak) / peak).min())
    calmar = ann_ret / abs(mdd) if mdd != 0 else 0
    return {"sharpe":round(sharpe,3), "ann_ret_pct":round(ann_ret*100,2), "ann_vol_pct":round(ann_vol*100,1),
            "mdd_pct":round(mdd*100,2), "calmar":round(calmar,3), "win_rate":round((ret>0).mean(),3), "n_days":len(ret)}

def group_backtest(df, factor_col, n_groups=10, hold=5, cost=COST):
    """分组回测: 每hold天按因子调仓, 做多Top组"""
    work = df.dropna(subset=[factor_col]).copy()
    n_stocks = work["stock_code"].nunique()
    if len(work) < 100:
        return {"error": f"数据不足 ({len(work)}行, {n_stocks}股)"}
    
    all_dates = sorted(work["trade_date"].unique())
    rebal_dates = all_dates[::hold]
    
    daily_rets = {}
    for i in range(len(rebal_dates)-1):
        rd = rebal_dates[i]
        nr = rebal_dates[i+1]
        
        # 当期截面选股
        day_data = work[work["trade_date"] == rd].copy()
        if len(day_data) < n_groups:
            continue
        
        day_data = day_data.sort_values(factor_col, ascending=False)
        n_st = len(day_data)
        grp_size = n_st // n_groups
        if grp_size == 0:
            continue
        
        top_codes = set(day_data.head(grp_size)["stock_code"])
        
        # 持有期每日收益
        hold_dates = [d for d in all_dates if rd < d <= nr]
        for hd in hold_dates:
            hd_data = work[work["trade_date"] == hd]
            held = hd_data[hd_data["stock_code"].isin(top_codes)]
            if len(held) > 0:
                daily_rets[hd] = held["ret"].mean()
    
    if not daily_rets:
        return {"error": "无有效持仓日"}
    
    ret_series = pd.Series(daily_rets).sort_index() - (1.0/hold) * cost
    metrics = compute_metrics(ret_series)
    return {"returns": ret_series, "metrics": metrics}

def combined_return(strat_rets, weights):
    """加权组合多个策略收益"""
    df = pd.DataFrame(strat_rets).fillna(0)
    total_w = sum(weights.values())
    result = pd.Series(0.0, index=df.index)
    for name, w in weights.items():
        if name in df.columns:
            result += df[name] * (w / total_w)
    return result

# ═══ 主流程 ═══

def main():
    t_start = time.time()
    
    print("=" * 80)
    print("  QSearch 真实因子回测 v1")
    print(f"  期间: {START} ~ {END}  |  费率: {COST*100:.1f}%  |  持有期: {HOLD}日  |  分组: {N_GROUPS}")
    print("  数据: 本地parquet缓存")
    print("=" * 80)
    
    # 1. 加载数据
    print(f"\n[1] 加载数据...")
    universe = load_universe("csi500_2026-06")
    # 截取前300只以减少加载时间
    universe = universe[:300]
    print(f"  -> CSI500 (首批{len(universe)}只)")
    
    t0 = time.time()
    ohlcv = load_ohlcv(universe, START, END)
    print(f"  -> OHLCV: {len(ohlcv):,}行, {ohlcv['stock_code'].nunique()}只 [{time.time()-t0:.1f}s]")
    
    t0 = time.time()
    mf = load_tushare_dir("moneyflow", universe, START, END)
    print(f"  -> 资金流: {len(mf):,}行 [{time.time()-t0:.1f}s]")
    
    t0 = time.time()
    db = load_tushare_dir("daily_basic", universe, START, END)
    print(f"  -> 日线基础: {len(db):,}行 [{time.time()-t0:.1f}s]")
    
    t0 = time.time()
    sf = load_tushare_dir("stk_factor_pro", universe, START, END)
    print(f"  -> 预计算因子: {len(sf):,}行 [{time.time()-t0:.1f}s]")
    
    # 2. 合并
    print(f"\n[2] 合并数据...")
    t0 = time.time()
    df = merge_data(ohlcv, mf, db, sf)
    print(f"  -> {len(df):,}行, {df['stock_code'].nunique()}只, {len(df.columns)}列 [{time.time()-t0:.1f}s]")
    
    # 3. 计算因子
    print(f"\n[3] 计算因子...")
    t0 = time.time()
    df = compute_factors(df)
    
    factor_defs = [
        ("F15 资金流强度", "f15_mf"),
        ("F7  52周新高", "f7_52w"),
        ("F3  20日低波动", "f3_lv20"),
        ("F4  60日低波动", "f4_lv60"),
        ("F10 AntiBeta", "f10_anti_beta"),
        ("F1  5日动量", "f1_mom5"),
        ("F2  10日动量", "f2_mom10"),
        ("REV5 5日反转", "f_rev5"),
        ("REV10 10日反转", "f_rev10"),
        ("MF_ACCEL 资金流突变", "f_mf_accel"),
    ]
    print(f"  -> {len(factor_defs)}个因子 [{time.time()-t0:.1f}s]")
    
    # 4. 单因子回测
    print(f"\n[4] 单因子分组回测...")
    results = {}
    all_returns = {}
    
    for name, col in factor_defs:
        if col not in df.columns:
            print(f"  ✗ {name:<22} 无数据")
            continue
        t0 = time.time()
        r = group_backtest(df, col, N_GROUPS, HOLD, COST)
        el = time.time()-t0
        if "error" in r:
            print(f"  ✗ {name:<22} {r['error']} [{el:.1f}s]")
        else:
            m = r["metrics"]
            results[name] = m
            all_returns[name] = r["returns"]
            print(f"  ✓ {name:<22} S={m['sharpe']:<7.3f} 年化={m['ann_ret_pct']:+6.1f}%  "
                  f"回撤={m['mdd_pct']:>5.1f}%  Calmar={m['calmar']:<6.3f}  胜率={m['win_rate']:.0%}  [{el:.1f}s]")
    
    print(f"  -> {len(results)}/{len(factor_defs)} 成功")
    
    # 5. 组合策略
    print(f"\n[5] 组合策略回测...")
    
    # S5: 低波动率动量
    for name in ["S5 低波动率动量", "M6 积极Alpha (真实MF)", "HYBRID 动量+反转+低波"]:
        if name == "S5 低波动率动量":
            factors = {"F15 资金流强度": 0.20, "F7  52周新高": 0.20, "F3  20日低波动": 0.20,
                       "F1  5日动量": 0.20, "F2  10日动量": 0.20}
        elif name == "M6 积极Alpha (真实MF)":
            factors = {"F15 资金流强度": 0.30, "F7  52周新高": 0.30,
                       "MF_ACCEL 资金流突变": 0.20, "F10 AntiBeta": 0.20}
        else:
            factors = {"F15 资金流强度": 0.40, "REV5 5日反转": 0.30, "F3  20日低波动": 0.30}
        
        valid = {k: v for k, v in factors.items() if k in all_returns}
        if len(valid) >= 2:
            w_sum = sum(valid.values())
            valid = {k: v/w_sum for k, v in valid.items()}
            sr = combined_return(all_returns, valid)
            m = compute_metrics(sr)
            results[name] = m
            print(f"  ✓ {name:<22} S={m['sharpe']:<7.3f} 年化={m['ann_ret_pct']:+6.1f}%  "
                  f"回撤={m['mdd_pct']:>5.1f}%  Calmar={m['calmar']:<6.3f}  胜率={m['win_rate']:.0%}")
    
    # 高胜率集中: F15 Top 5%
    t0 = time.time()
    r_conc = group_backtest(df, "f15_mf", n_groups=20, hold=HOLD, cost=COST)
    if "error" not in r_conc:
        m = r_conc["metrics"]
        results["CONC 高胜率集中 (F15 Top5%)"] = m
        print(f"  ✓ {'CONC 高胜率集中 (F15 Top5%)':<22} S={m['sharpe']:<7.3f} 年化={m['ann_ret_pct']:+6.1f}%  "
              f"回撤={m['mdd_pct']:>5.1f}%  Calmar={m['calmar']:<6.3f}  胜率={m['win_rate']:.0%}")
    
    # ═══ 报告 ═══
    print(f"\n{'=' * 80}")
    print(f"  最终报告")
    print(f"{'=' * 80}")
    print(f"\n  排名 {'策略':<24} {'Sharpe':<8} {'年化%':<8} {'波动%':<7} {'回撤%':<7} {'Calmar':<8} {'胜率':<6}")
    print(f"  {'─' * 80}")
    
    sorted_r = sorted(results.items(), key=lambda x: -x[1]["sharpe"])
    for i, (n, m) in enumerate(sorted_r, 1):
        print(f"  {i:<2}  {n:<24} S={m['sharpe']:<6.3f} {m['ann_ret_pct']:+6.1f}%  {m['ann_vol_pct']:>4.0f}%  "
              f"{m['mdd_pct']:>5.1f}%  {m['calmar']:<6.3f} {m['win_rate']:.0%}")
    
    total = time.time() - t_start
    print(f"\n  总耗时: {total:.0f}s | 数据: 本地parquet | 可重复验证")
    print(f"{'=' * 80}\n")
    return results, df

if __name__ == "__main__":
    main()
