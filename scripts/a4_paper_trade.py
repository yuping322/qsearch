"""A4_ref Paper Trade — daily picks output for manual execution.
Outputs a markdown table to stdout + logs paper NAV.

Usage:
    .venv/bin/python scripts/a4_paper_trade.py [--date YYYY-MM-DD]
"""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from datetime import datetime
from strategies.a4_ref_factor import A4RefFactor

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "output", "a4_ref_analysis", "paper_trade")
os.makedirs(OUT_DIR, exist_ok=True)
PAPER_LOG = os.path.join(OUT_DIR, "daily_picks.csv")
PAPER_NAV = os.path.join(OUT_DIR, "paper_nav.csv")
PAPER_CONFIG = os.path.join(os.path.dirname(OUT_DIR), "paper_config.json")

ASSUMED_AUM = 500_000  # ¥500,000 account simulation
SINGLE_STOCK_PCT = 0.05  # 5% max
TOP_N = 20


def load_paper_nav():
    if os.path.exists(PAPER_NAV):
        return pd.read_csv(PAPER_NAV, parse_dates=["date"]).set_index("date")["nav"].to_dict()
    return {}


def save_paper_nav(nav_dict):
    df = pd.DataFrame(list(nav_dict.items()), columns=["date", "nav"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    df.to_csv(PAPER_NAV, index=False)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="A4_ref Paper Trade")
    parser.add_argument("--date", type=str, default=None, help="Target date (YYYY-MM-DD)")
    parser.add_argument("--aum", type=float, default=ASSUMED_AUM, help="Simulated AUM")
    parser.add_argument("--top-n", type=int, default=TOP_N, help="Number of picks")
    args = parser.parse_args()

    factor = A4RefFactor(margin_window=5, industry_neutral=True, vol_scale=True)
    picks = factor.get_picks(date=args.date, top_n=args.top_n, min_stocks=100)

    dt = picks.get("date", "unknown")
    n_stocks = picks.get("n_stocks", 0)
    ic = picks.get("ic")
    sq = picks.get("signal_quality", {})
    buys = picks.get("buy", [])
    detail = picks.get("sell", [])

    # Track paper NAV
    nav_history = load_paper_nav()
    prev_nav = list(nav_history.values())[-1] if nav_history else 1.0

    print(f"# A4_ref 多头调仓清单 — {dt}")
    print(f"账户假设资金: ¥{args.aum:,.0f}    单股上限: {SINGLE_STOCK_PCT:.0%}    行业上限: 20%")
    print()
    print(f"信号统计: 覆盖 {n_stocks} 只股票,  Top5d IC={ic:+.4f}" if ic else f"信号统计: 覆盖 {n_stocks} 只股票")
    print(f"信号离散度: {sq.get('signal_spread', 0):.4f}  HHI: {sq.get('herfindahl', 0):.4f}")
    print()

    if not buys:
        print("**无有效信号 — 静默期**")
        return

    prev_picks = []
    if os.path.exists(PAPER_LOG):
        prev = pd.read_csv(PAPER_LOG, parse_dates=["date"])
        if not prev.empty:
            last_date = prev["date"].max()
            prev_picks = prev[prev["date"] == last_date]["stock_code"].tolist()

    print("| 代码 | 名称 | 行业 | 权重 | 理论金额 | 调仓动作 |")
    print("|------|------|------|------|---------|---------|")
    new_codes = set()
    for item in buys:
        code = item.get("code", "")
        name = item.get("name", "")
        ind = item.get("industry", "")
        w = item.get("weight", 0)
        amt = w * args.aum
        action = "持有" if code in prev_picks else "新增"
        new_codes.add(code)
        print(f"| {code} | {name} | {ind} | {w:.1%} | ¥{amt:,.0f} | {action} |")

    exited = [c for c in prev_picks if c not in new_codes]
    if exited:
        print(f"\n平仓: {', '.join(exited[:10])}{'...' if len(exited)>10 else ''}")

    # Paper NAV update
    paper_nav = prev_nav
    if "forward_return" in picks:
        fwd = picks["forward_return"]
        paper_nav = prev_nav * (1 + fwd)

    nav_history[dt] = paper_nav
    save_paper_nav(nav_history)
    print(f"\nPaper NAV: {prev_nav:.6f} → {paper_nav:.6f} ({((paper_nav/prev_nav)-1)*100:+.2f}%)")
    print(f"30日 paper 累计: {(paper_nav-1)*100:.2f}%")

    # Save picks for tomorrow's comparison
    log_row = pd.DataFrame([{"date": dt, "stock_code": item.get("code",""),
                              "name": item.get("name",""), "industry": item.get("industry",""),
                              "weight": item.get("weight",0)} for item in buys])
    log_header = not os.path.exists(PAPER_LOG)
    log_row.to_csv(PAPER_LOG, mode="a", header=log_header, index=False)

    # Save as markdown
    md_path = os.path.join(OUT_DIR, f"picks_{dt}.md")
    with open(md_path, "w") as f:
        lines = [
            f"# A4_ref 多头调仓清单 — {dt}",
            f"账户假设资金: ¥{args.aum:,.0f}    单股上限: {SINGLE_STOCK_PCT:.0%}",
            "",
            "| 代码 | 名称 | 行业 | 权重 | 理论金额 |",
            "|------|------|------|------|---------|",
        ]
        for item in buys:
            w = item.get("weight", 0)
            a = w * args.aum
            lines.append(f"| {item.get('code','')} | {item.get('name','')} | "
                         f"{item.get('industry','')} | {w:.1%} | ¥{a:,.0f} |")
        lines.extend([
            "",
            f"覆盖: {n_stocks} 只    IC: {ic:+.4f}" if ic else f"覆盖: {n_stocks} 只",
            f"Paper NAV: {paper_nav:.6f}",
        ])
        f.write("\n".join(lines) + "\n")

    print(f"\nMarkdown saved -> {md_path}")
    print("\n---")
    print("风控提示: 回撤>-8%减半仓; >-15%全部平仓; 市场日跌>5%暂停做多")
    print("6月/1月偏弱, 9月/2月偏强 (A4_ref 季节规律)")


if __name__ == "__main__":
    main()
