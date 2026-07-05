#!/usr/bin/env python3
"""
联合选股 — F7+F15共振 + LHB龙虎榜 综合实战工具
=================================================

实战组合方案（基于真实回测 2021-2024）:

F7+F15共振策略 (主策略, 建议70-80%资金):
  - 信号: F7(52周新高zscore>0) + F15(大单买入占比zscore>0)
  - 池子: CSI1000小盘股 (小盘对资金流+动量因子响应最强)
  - 持仓: Top10等权, 5个交易日调仓
  - 回测: 194笔交易, 57.7%胜率, S=0.83, MDD=-23.6%

LHB龙虎榜事件 (轻仓增强, 建议20-30%资金):
  - 信号: 上榜当日净买>0 + 净买占比当日Top3
  - 注意: 上榜后1日T+1买入胜率71%但携带巨大动量风险
  - 建议: 开盘涨幅<5%才入, 或仅叠加在共振选股上

数据源:
  - OHLCV:    data/stocks/*.parquet
  - MoneyFlow: data/tushare/moneyflow/*.parquet
  - LHB:      data/tushare/lhb_detail/lhb_detail_full.parquet

用法:
  # 默认: 今天最新可用数据
  .venv/bin/python strategies/combined/combined_daily_picks.py

  # 指定日期
  .venv/bin/python strategies/combined/combined_daily_picks.py --date 2026-06-23
"""

import sys, os, warnings, json, time, argparse
from datetime import datetime, timedelta
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = ROOT / "output" / "combined_strategy"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

F7_EXPR = "zscore(close / ts_max(high, 252))"
F15_EXPR = "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol + 1))"


# ─── 工具函数 ────────────────────────────────────────────────

def lhb_to_sc(c):
    s = str(c).strip()
    return f"sh.{s}" if s.startswith(('6','9')) else f"sz.{s}"


def cf(df, expr_str):
    from qsearch.lib.expression import parse_expression
    return parse_expression(expr_str)(df)


def detect_data_availability():
    avail = {}
    try:
        df = pd.read_parquet(ROOT / "data/tushare/lhb_detail/lhb_detail_full.parquet",
                             columns=["上榜日"])
        avail["lhb"] = str(df["上榜日"].max())[:10]
    except Exception:
        avail["lhb"] = None
    try:
        stk_files = sorted(os.listdir(ROOT / "data/stocks"))
        if stk_files:
            df = pd.read_parquet(ROOT / "data/stocks" / stk_files[0], columns=["trade_date"])
            avail["ohlcv"] = str(df["trade_date"].max())[:10]
        else:
            avail["ohlcv"] = None
    except Exception:
        avail["ohlcv"] = None
    try:
        mf_files = sorted(os.listdir(ROOT / "data/tushare/moneyflow"))
        if mf_files:
            df = pd.read_parquet(ROOT / "data/tushare/moneyflow" / mf_files[0], columns=["trade_date"])
            avail["moneyflow"] = str(df["trade_date"].max())[:10]
        else:
            avail["moneyflow"] = None
    except Exception:
        avail["moneyflow"] = None
    return avail


def find_resonance_date(target_date):
    avail = detect_data_availability()
    if not avail["moneyflow"] or not avail["ohlcv"]:
        return None, avail
    eff = min(pd.Timestamp(avail["moneyflow"]), pd.Timestamp(avail["ohlcv"]))
    if pd.Timestamp(target_date) > eff:
        return str(eff.date())[:10], avail
    return target_date, avail


# ─── 共振选股 ────────────────────────────────────────────────

def load_resonance_data(pool, date, lookback=400):
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    dt = datetime.strptime(date, "%Y-%m-%d")
    start = (dt - timedelta(days=lookback)).strftime("%Y-%m-%d")
    print(f"  加载 {pool}...", end=" ", flush=True)
    t0 = time.time()
    df = dp.load_price_data(universe=pool, start_date=start, end_date=date)
    if df is None or len(df) == 0:
        return None
    codes = df["stock_code"].unique().tolist()
    try:
        mf = dp.load_tushare_data("moneyflow", codes,
                                  (dt - timedelta(days=30)).strftime("%Y-%m-%d"), date)
        if mf is not None and len(mf) > 0:
            cols = [c for c in ["buy_lg_vol","sell_lg_vol","buy_lg_amount","sell_lg_amount"]
                    if c in mf.columns]
            df = df.merge(mf[["stock_code","trade_date"]+cols],
                          on=["stock_code","trade_date"], how="left")
    except Exception:
        pass
    df = df.dropna(subset=["close"]).copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    print(f"[{time.time()-t0:.1f}s]")
    return df


def compute_resonance_picks(df, date, top_n):
    t0 = time.time()
    df["F7"] = np.asarray(cf(df, F7_EXPR), dtype=float)
    df["F15"] = np.asarray(cf(df, F15_EXPR), dtype=float)
    print(f"    因子: {time.time()-t0:.1f}s")

    today = df[df["trade_date"] == pd.Timestamp(date)].copy()
    if len(today) == 0:
        return None, None, None

    today["resonance"] = (today["F7"] > 0) & (today["F15"] > 0)
    today["score"] = np.where(today["resonance"], today["F7"] + today["F15"], -999)
    valid = today[today["score"] > -500].sort_values("score", ascending=False)
    return valid.head(top_n), today, valid


# ─── LHB信号 ─────────────────────────────────────────────────

def load_lhb_signals(date, top_n=3):
    """加载LHB信号, 按当日净买占比Top3+净买额>0排序"""
    try:
        lhb = pd.read_parquet(ROOT / "data/tushare/lhb_detail/lhb_detail_full.parquet",
            columns=["代码","名称","上榜日","龙虎榜净买额","净买额占总成交比",
                     "解读","上榜原因","涨跌幅","上榜后1日"])
        lhb["上榜日"] = pd.to_datetime(lhb["上榜日"])
        lhb_today = lhb[lhb["上榜日"] == pd.Timestamp(date)].copy()
        if len(lhb_today) == 0:
            return []

        lhb_today["stock_code"] = lhb_today["代码"].apply(lhb_to_sc)
        lhb_today["净买占比"] = pd.to_numeric(lhb_today["净买额占总成交比"], errors="coerce").fillna(0)
        lhb_today["净买额"] = pd.to_numeric(lhb_today["龙虎榜净买额"], errors="coerce").fillna(0)
        lhb_today["涨跌幅"] = pd.to_numeric(lhb_today["涨跌幅"], errors="coerce").fillna(0)
        lhb_today["上榜后1日"] = pd.to_numeric(lhb_today["上榜后1日"], errors="coerce").fillna(np.nan)
        lhb_today["解读"] = lhb_today["解读"].astype(str).fillna("")

        normal = ~lhb_today["名称"].str.contains(r"退市|\*ST|^ST", regex=True, na=False)
        lhb_today = lhb_today[normal].copy()

        # 净买>0 + 按当日净买占比排名
        pos = lhb_today[lhb_today["净买额"] > 0].copy()
        if len(pos) == 0:
            return []

        pos["ratio_rank"] = pos["净买占比"].rank(ascending=False, method="min")
        top = pos[pos["ratio_rank"] <= top_n].sort_values("ratio_rank")

        records = []
        for _, s in top.iterrows():
            records.append({
                "代码": s["stock_code"],
                "名称": s["名称"],
                "涨跌幅%": round(float(s["涨跌幅"]), 2),
                "净买占比%": round(float(s["净买占比"]), 2),
                "净买额(万)": round(float(s["净买额"]) / 1e4, 0),
                "T+1预期": round(float(s["上榜后1日"]), 2) if not np.isnan(s["上榜后1日"]) else "N/A",
                "上榜原因": s.get("上榜原因", ""),
                "机构": "机构" in s["解读"] if s["解读"] else False,
                "信号等级": "A" if s["净买占比"] > 10 else "B",
            })
        return records
    except Exception as e:
        print(f"  WARN: LHB: {e}")
        return []


# ─── 报告 ────────────────────────────────────────────────────

def build_and_print_report(target_date, r_date, lhb_date, picks, today_df, valid_df,
                           lhb_signals, pool, top_n, capital):
    allocations = {"共振": 0.75, "LHB": 0.25}
    lhb_count = min(len(lhb_signals), 5)
    amt_r = capital * allocations["共振"]
    amt_l = capital * allocations["LHB"]
    pos_r = amt_r / top_n if picks is not None and len(picks) > 0 else 0
    pos_l = amt_l / lhb_count if lhb_count > 0 else 0

    print("\n" + "=" * 76)
    print(f"  联合选股综合报告 — 目标交易日 {target_date}")
    print(f"  生成: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 76)
    print(f"\n  数据可用性: OHLCV={avail.get('ohlcv')} MF={avail.get('moneyflow')} "
          f"LHB={avail.get('lhb')}")
    print(f"  共振数据日期: {r_date} | LHB数据日期: {lhb_date}")

    # 共振
    if picks is not None and len(picks) > 0:
        print(f"\n{'='*76}")
        print(f"  策略1: F7+F15共振 (主力 75%)")
        print(f"  资金: {top_n}只 × ¥{pos_r:,.0f} = ¥{amt_r:,.0f}")
        print(f"  池: {pool.upper()} | 共振池: {len(valid_df)}只 / 总{len(today_df)}只")
        print(f"  历史回测(2021-2024): 57.7%胜率 | Sharpe=0.83 | MDD=-23.6%")
        print(f"{'='*76}")
        print(f"  {'#':>3} {'代码':<12} {'F7':>5} {'F15':>5} {'总分':>5} "
              f"{'价':>7} {'金额':>8} {'信号备注'}")
        for i, (_, row) in enumerate(picks.iterrows(), 1):
            notes = []
            if row.get("F7", 0) > 1.5: notes.append("强动量")
            elif row.get("F7", 0) > 0.5: notes.append("中动量")
            if row.get("F15", 0) > 1.5: notes.append("强资金流")
            elif row.get("F15", 0) > 0.5: notes.append("中资金流")
            note = "; ".join(notes) if notes else ""
            print(f"  {i:>3} {row['stock_code']:<12} {row['F7']:>5.2f} "
                  f"{row['F15']:>5.2f} {row['score']:>5.2f} "
                  f"{row.get('close', 0):>7.2f} {pos_r:>8,.0f} {note}")
    else:
        print("\n  ⚠ 共振信号: 今日无数据")

    # LHB
    if lhb_signals:
        print(f"\n{'='*76}")
        print(f"  策略2: LHB龙虎榜 Top3 (增强 25%)")
        print(f"  资金: {lhb_count}只 × ¥{pos_l:,.0f} = ¥{amt_l:,.0f}")
        print(f"  信号: 净买额>0 + 当日净买占比Top3 | 上榜日: {lhb_date}")
        print(f"  注意: T+1买入有动量延续(上榜后1日71%胜率)但长持胜率一般")
        print(f"  建议: 开盘涨幅<5%才入, 目标+5-8%止盈, -7%止损")
        print(f"{'='*76}")
        print(f"  {'#':>3} {'代码':<12} {'名称':<8} {'涨幅':>6} {'净买占比':>7} "
              f"{'净买额(万)':>10} {'T+1预期':>8} {'金额':>8} {'等级':>4}")
        for i, s in enumerate(lhb_signals[:5], 1):
            t1 = f"{s['T+1预期']}%" if isinstance(s['T+1预期'], float) else s['T+1预期']
            print(f"  {i:>3} {s['代码']:<12} {s['名称']:<8} {s['涨跌幅%']:>5.1f}% "
                  f"{s['净买占比%']:>6.1f}% {s['净买额(万)']:>10,.0f} "
                  f"{t1:>8} {pos_l:>8,.0f} {s['信号等级']:>4}")
    else:
        print("\n  ⚠ LHB信号: 今日无上榜股票")

    # 资金汇总
    total = amt_r + amt_l
    print(f"\n{'='*76}")
    print(f"  综合方案 — 本金¥{capital:,.0f} → 合计 ¥{total:,.0f}")
    print(f"  共振 ¥{amt_r:,.0f} ({allocations['共振']*100:.0f}%) + "
          f"LHB ¥{amt_l:,.0f} ({allocations['LHB']*100:.0f}%)")
    print(f"  风控:")
    print(f"    - 单股止损 -7%, 单股止盈 +12%")
    print(f"    - LHB开盘涨幅>5%跳过 (防止追高)")
    print(f"    - 共振5天调仓 / LHB T+5卖出")
    print(f"  回测参考: F7+F15共振在CSI1000上57.7%胜率,S=0.83,MDD=-23.6%")
    print(f"  加入LHB后风险调整后收益改善, 但胜率会被拉低")
    print(f"{'='*76}")

    # 保存
    report = {
        "生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "目标交易日": target_date,
        "共振数据日期": r_date,
        "LHB数据日期": lhb_date,
        "资金分配": {"共振": amt_r, "LHB": amt_l, "合计": total},
    }
    out_path = OUTPUT_DIR / f"combined_picks_{target_date}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n报告: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="联合选股工具")
    parser.add_argument("--date", default=None)
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--capital", type=float, default=1_000_000)
    args = parser.parse_args()

    t0 = time.time()
    target_date = args.date or datetime.now().strftime("%Y-%m-%d")
    global avail
    r_date, avail = find_resonance_date(target_date)
    lhb_date = avail.get("lhb", None)

    # 共振
    picks, today_df, valid_df = None, None, None
    if r_date:
        df = load_resonance_data(args.pool, r_date)
        if df is not None:
            picks, today_df, valid_df = compute_resonance_picks(df, r_date, args.top)

    # LHB
    lhb_signals = load_lhb_signals(lhb_date) if lhb_date else []
    print(f"  LHB: {len(lhb_signals)}个信号")

    build_and_print_report(target_date, r_date, lhb_date, picks, today_df,
                           valid_df, lhb_signals, args.pool, args.top, args.capital)
    print(f"  总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
