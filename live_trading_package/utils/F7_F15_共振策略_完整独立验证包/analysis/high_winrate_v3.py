#!/usr/bin/env python3
"""
高胜率策略 V3 — 20日持有期深挖
===============================
V2 发现：HC1(F7+F15) Top3 持20天 → 56.7% 胜率。
V3 深挖 20 天维度：
  1. 所有因子组合 × 不同集中度
  2. 止盈止损退出规则
  3. 共振入场（F7+F15 双高）
  4. 信号强度阈值
  5. 不同持有期（15/20/30天）
  6. 市场趋势过滤
"""
import sys, os, warnings, time, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
import numpy as np
import pandas as pd

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "output", "high_winrate")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def cf(price_df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(price_df)

def load_data(pool="csi500", start="2021-01-01", end="2025-12-31"):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=end)
    if df is None or len(df) == 0:
        return None
    codes = df["stock_code"].unique().tolist()
    try:
        mf = dp.load_tushare_data("moneyflow", codes, start, end)
        if mf is not None and len(mf) > 0:
            cols = ["buy_lg_vol","sell_lg_vol","buy_lg_amount","sell_lg_amount",
                    "buy_elg_vol","sell_elg_vol","net_mf_vol","net_mf_amount"]
            avail = [c for c in cols if c in mf.columns]
            df = df.merge(mf[["stock_code","trade_date"]+avail],
                         on=["stock_code","trade_date"], how="left")
    except:
        pass
    return df

def _m(arr):
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    if n == 0:
        return {"n_trades":0,"win_rate":0}
    wins = arr > 0
    nw = int(wins.sum())
    cum = (1 + arr).cumprod()
    mdd = (cum / np.maximum.accumulate(cum) - 1).min()
    return {
        "n_trades": n, "win_rate": round(float(nw/n), 4),
        "avg_return": round(float(arr.mean()), 6),
        "total_return": round(float((1+arr).prod()-1), 4),
        "avg_win": round(float(arr[wins].mean()), 6) if nw > 0 else 0,
        "avg_loss": round(float(arr[~wins].mean()), 6) if nw < n else 0,
        "max_drawdown": round(float(mdd), 6),
        "median_return": round(float(np.median(arr)), 6),
    }

def bt(df, score_col, dates, holding=20, top_n=3, threshold_pct=None,
       stop_loss=None, take_profit=None, cost=0.0015):
    """回测函数，支持止盈止损"""
    trade_rets = []
    daily_rets = []
    rb_dates = dates[::holding]

    for i, rb in enumerate(rb_dates):
        if i+1 >= len(rb_dates):
            break
        nxt = rb_dates[i+1]

        rb_slice = df[df["trade_date"] == rb].dropna(subset=[score_col])
        if len(rb_slice) == 0:
            continue

        vals = rb_slice[score_col].values
        if threshold_pct is not None:
            thr = np.percentile(vals, 100*(1-threshold_pct))
            selected = rb_slice[vals >= thr]
        elif top_n is not None:
            idx = np.argsort(-vals)[:top_n]
            selected = rb_slice.iloc[idx]
        else:
            continue

        if len(selected) < 1:
            continue

        codes = selected["stock_code"].values
        closes = selected["close"].values

        # 持有期内逐日
        hold_mask = (df["trade_date"] > rb) & (df["trade_date"] <= nxt)
        hold = df.loc[hold_mask].sort_values("trade_date")

        for hd, grp in hold.groupby("trade_date"):
            di = grp.set_index("stock_code")[["pct_change"]]
            dret = []
            for sc in codes:
                if sc in di.index:
                    r = float(di.loc[sc,"pct_change"] or 0)/100
                    dret.append(r)
            if dret:
                daily_rets.append(np.mean(dret))

        # 整段持有期，带止盈止损
        period_rets = []
        for sc, ec in zip(codes, closes):
            if np.isnan(ec) or ec == 0:
                continue
            rows = hold[hold["stock_code"] == sc]
            if len(rows) == 0:
                continue

            xc = rows["close"].values[-1]
            r = xc/ec - 1 - cost*2

            # 止盈止损（逐日检查）
            if stop_loss is not None or take_profit is not None:
                for _, rr in rows.iterrows():
                    cc = rr["close"]
                    dret = cc/ec - 1
                    if stop_loss is not None and dret <= stop_loss:
                        r = stop_loss - cost
                        break
                    if take_profit is not None and dret >= take_profit:
                        r = take_profit - cost
                        break
            period_rets.append(r)

        if period_rets:
            trade_rets.append(np.mean(period_rets))

    if len(trade_rets) == 0:
        return None

    tm = _m(np.array(trade_rets))
    dm = _m(np.array(daily_rets))

    sharpe = round(float(dm["avg_return"]/max(np.array(daily_rets).std(),1e-10)*np.sqrt(252)), 4)

    return {
        "trade": tm,
        "daily": {"n_days": dm["n_trades"], "daily_sharpe": sharpe,
                  "daily_total_ret": dm["total_return"], "daily_max_dd": dm["max_drawdown"]}
    }

def main():
    print("="*70, flush=True)
    print("  高胜率策略 V3 — 20 日持有期深挖", flush=True)
    print("="*70, flush=True)

    POOL="csi500"; START="2021-01-01"; END="2025-12-31"
    print(f"\n{POOL} {START}~{END}", flush=True)
    t0 = time.time()

    print("\n[1] 加载数据...", flush=True)
    df = load_data()
    if df is None: return
    df = df.sort_values(["stock_code","trade_date"]).reset_index(drop=True)
    dates = sorted(df["trade_date"].unique())
    print(f"  {len(df)}行, {df['stock_code'].nunique()}股票, {len(dates)}天", flush=True)

    print("[2] 预计算因子...", flush=True)
    exprs = {
        "f_F7":"zscore(close/ts_max(high,252))",
        "f_F15":"zscore(buy_lg_vol/(buy_lg_vol+sell_lg_vol+1))",
        "f_F15B":"zscore(buy_lg_amount/(buy_lg_amount+sell_lg_amount+1))",
        "f_F3":"zscore(negate(ts_std(returns,20)))",
        "f_F2":"zscore(ts_delta(close,10)/ts_mean(close,10))",
    }
    for n, e in exprs.items():
        df[n] = np.asarray(cf(df, e), dtype=float)
    print(f"  {list(exprs.keys())}", flush=True)

    # 组合得分
    df["s_HC1"] = (df["f_F7"]+df["f_F15"])/2
    df["s_HC1B"] = (df["f_F7"]+df["f_F15B"])/2
    df["s_HC3"] = (df["f_F7"]+df["f_F15"]+df["f_F3"])/3
    df["s_S5"] = (df["f_F7"]+df["f_F15"]+df["f_F3"]+df["f_F2"]+np.maximum(df["f_F3"],df["f_F7"]))/5
    df["s_M6"] = (df["f_F7"]*0.3 + df["f_F15"]*0.3 + df["f_F15B"]*0.2 + df["f_F3"]*0.2)  # 类M6权重
    # 共振信号：F7和F15都是正分
    df["s_conf"] = np.where((df["f_F7"]>0)&(df["f_F15"]>0),
                            (df["f_F7"]+df["f_F15"])/2, -999)

    results = {}

    def add(k, sc, **kw):
        r = bt(df, sc, dates, **kw)
        if r and r["trade"]["n_trades"]>0:
            results[k] = r
            dm = r["daily"]
            tm = r["trade"]
            print(f"  {k[:55]:55s} wr={tm['win_rate']:.1%} n={tm['n_trades']:>3} "
                  f"ret={dm['daily_total_ret']:>7.1%} sh={dm.get('daily_sharpe',0):.3f} "
                  f"win%={tm['avg_win']:.2%} loss%={tm['avg_loss']:.2%}", flush=True)

    # ── 3a. 20天 × 不同因子 × 不同集中度 ──
    print("\n[3a] 20天持有 × 因子组合 × 集中度...", flush=True)
    for n in [3,5,10]:
        for sc,label in [("s_HC1","HC1"),("s_HC1B","HC1B"),("s_HC3","HC3"),("s_S5","S5"),("s_M6","M6")]:
            add(f"20_{label}_top{n}", sc, holding=20, top_n=n)

    # ── 3b. 不同持有期 (15/20/30天) ──
    print("\n[3b] 持有期扫描 (HC1 Top3/Top5)...", flush=True)
    for h in [10,15,20,30]:
        add(f"H{h}_HC1_top3", "s_HC1", holding=h, top_n=3)
        add(f"H{h}_HC1_top5", "s_HC1", holding=h, top_n=5)
        add(f"H{h}_HC3_top5", "s_HC3", holding=h, top_n=5)

    # ── 3c. 止盈止损 ──
    print("\n[3c] 止损/止盈 (20天 HC1 Top3)...", flush=True)
    for sl in [None,-0.05,-0.07,-0.10]:
        for tp in [None,0.10,0.15,0.20]:
            if sl is None and tp is None:
                continue
            tag = f"SL{str(sl or '0')[:5]}_TP{str(tp or '0')[:5]}"
            add(f"20_HC1_top3_{tag}", "s_HC1", holding=20, top_n=3, stop_loss=sl, take_profit=tp)

    # ── 3d. 共振入场（F7和F15都是正分才开仓）──
    print("\n[3d] 共振入场 (F7+F15 双正)...", flush=True)
    for n in [3,5,10]:
        add(f"20_CONF_top{n}", "s_conf", holding=20, top_n=n)

    # ── 3e. 信号强度阈值 ──
    print("\n[3e] 信号强度阈值 (HC1)...", flush=True)
    for pct in [0.02, 0.05, 0.10]:
        for n in [None]:
            add(f"20_HC1_P{pct:.0%}", "s_HC1", holding=20, threshold_pct=pct)
        # 结合 Top N + 阈值
        add(f"20_HC1_top3_P{pct:.0%}", "s_HC1", holding=20, threshold_pct=pct, top_n=3)

    # ── 3f. V1 最佳在20天尺度验证 ──
    print("\n[3f] V1 最佳组合 20天验证...", flush=True)
    # HC3_MF_Defense on 20 day
    add(f"20_HC3_top10", "s_HC3", holding=20, top_n=10)
    add(f"20_HC3_top20", "s_HC3", holding=20, top_n=20)
    # 等权S5
    add(f"20_S5_top3", "s_S5", holding=20, top_n=3)
    add(f"20_S5_top5", "s_S5", holding=20, top_n=5)

    # ── 4. 排名报告 ──
    print("\n[4] 排名...", flush=True)
    valid = [(k,v) for k,v in results.items()
             if v["trade"]["n_trades"]>=5
             and v["daily"]["daily_total_ret"] not in (0,"nan",None)]

    for title, sfn in [("按胜率", lambda x: -x[1]["trade"]["win_rate"]),
                       ("按Sharpe", lambda x: -x[1]["daily"].get("daily_sharpe",0)),
                       ("按总收益", lambda x: -x[1]["daily"]["daily_total_ret"])]:
        items = sorted(valid, key=sfn)
        print(f"\n  ┌─ {title}", flush=True)
        print(f"  │ {'排名':>3}  {'名称':<50} {'胜率':>6} {'交易':>5} {'总收益':>8} {'Sharpe':>7}", flush=True)
        print(f"  │ {'─'*80}", flush=True)
        for i,(k,v) in enumerate(items[:20],1):
            tm = v["trade"]; dm = v["daily"]
            print(f"  │ {i:>3}  {k:<50} {tm['win_rate']:>6.1%} {tm['n_trades']:>5} "
                  f"{dm['daily_total_ret']:>7.1%} {dm.get('daily_sharpe',0):>7.3f}", flush=True)

    # 保存
    out = {"config":{"pool":POOL},"results":results}
    op = os.path.join(OUTPUT_DIR,"high_winrate_v3_results.json")
    with open(op,"w") as f:
        json.dump(out,f,indent=2,default=str)
    print(f"\n  保存: {op}", flush=True)
    print(f"  总耗时: {time.time()-t0:.0f}s", flush=True)

if __name__=="__main__":
    main()
