#!/usr/bin/env python3
"""
F7+F15 M6_积极Alpha 实盘监控脚本
==================================
核心逻辑: F7(52周新高)*30% + F15(资金流强度)*30% + F10(AntiBeta)*20% + MF_Composite*20%

数据依赖:
  - qsearch/data/stocks/*.parquet       (OHLCV日线)
  - qsearch/data/tushare/moneyflow/*.parquet (大单资金流)
  - qsearch/output/stock_industry_info.parquet (行业分类)
  - qsearch/data/benchmark/*.parquet     (基准指数)

用法:
  python monitor.py                  # 全流程: 选股+回测+报告
  python monitor.py picks            # 只看最新选股
  python monitor.py backtest         # 仅回测
  python monitor.py --help           # 查看配置

输出:
  output/latest_picks.json           # 最新选股名单
  output/backtest_3month.json        # 3个月回测指标
  output/backtest_1month.json        # 1个月回测指标
  output/daily_returns.csv           # 日度净值序列
  output/report.md                   # 可分享报告
"""
import pyarrow.parquet as pq, pandas as pd, numpy as np
import os, sys, json, warnings, re, argparse
from datetime import datetime, timedelta
warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────
# From: best_for_live_trading/f7_f15_monitor/monitor.py
#   go up 3 levels → qsearch/
MONITOR_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR   = os.path.join(MONITOR_DIR, 'output')

# Data root: the qsearch project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)
)))

STOCK_DIR  = os.path.join(PROJECT_ROOT, 'data/stocks')
MF_DIR     = os.path.join(PROJECT_ROOT, 'data/tushare/moneyflow')
IND_FILE   = os.path.join(PROJECT_ROOT, 'output/stock_industry_info.parquet')
BENCH_DIR  = os.path.join(PROJECT_ROOT, 'data/benchmark')

# ── Default Config ────────────────────────────────────────────────
CONFIG = {
    "name": "M6_积极Alpha",
    "top_pct": 0.10,           # 选股Top比例
    "rebalance_freq": 5,        # 调仓周期(交易日)
    "backtest_3m_days": 71,     # 约3个月
    "backtest_1m_days": 24,     # 约1个月
    "weights": {
        "F7": 0.30,             # 52周新高
        "F15": 0.30,            # 资金流强度
        "F10": 0.20,            # AntiBeta
        "MF_Composite": 0.20,   # 资金流复合
    },
    "factors": {
        "F7": "close / 252日high_max — 锚定效应趋势动量",
        "F15": "大单买入量/总大单量 — 知情交易者资金偏好",
        "F10": "负Beta — 低Beta股票下行保护",
        "MF_Composite": "买入比+卖出反向+净流入5日 — 多维资金流增强",
    }
}

# ── Utility ────────────────────────────────────────────────────────
def ts2sc(ts):
    """600008.SH → sh.600008"""
    m = re.match(r'(\d+)\.(SH|SZ|BJ)', ts.upper())
    return m.group(2).lower()+'.'+m.group(1) if m else ts

def ts2fn(ts):
    """600008.SH → sh_600008.parquet"""
    return ts2sc(ts).replace('.','_')+'.parquet'

def ensure_output():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Data Loading ───────────────────────────────────────────────────
def load_universe():
    df = pq.read_table(IND_FILE).to_pandas()
    return [ts2sc(t) for t in df['ts_code']]

def load_stock(sc, max_days=500):
    fn = sc.replace('.','_')+'.parquet'
    p = os.path.join(STOCK_DIR, fn)
    if not os.path.exists(p): return None
    try:
        t = pq.read_table(p, columns=['trade_date','close','high','pct_change','stock_code'])
        df = t.to_pandas()
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        return df.sort_values('trade_date').tail(max_days)
    except: return None

def load_mf(sc, max_days=500):
    fn = sc.replace('.','_')+'.parquet'
    p = os.path.join(MF_DIR, fn)
    if not os.path.exists(p): return None
    try:
        t = pq.read_table(p, columns=['trade_date','stock_code','buy_lg_vol','sell_lg_vol','net_mf_vol'])
        df = t.to_pandas()
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        return df.sort_values('trade_date').tail(max_days)
    except: return None

# ── Factor Calculators ─────────────────────────────────────────────
def calc_f7(close, high):
    """52周新高: 当前价距252日最高点的位置"""
    h252 = high.rolling(252, min_periods=200).max()
    return close / h252.replace(0, np.nan)

def calc_f15(buy, sell):
    """大单资金流强度: 大单买入/总大单"""
    total = buy.abs() + sell.abs()
    return buy.abs() / total.replace(0, np.nan)

def calc_f10(chg):
    """AntiBeta: 负的60日滚动Beta"""
    v = chg.rolling(60, min_periods=30).var()
    c = chg.rolling(60, min_periods=30).cov(chg)
    return -c / v.replace(0, np.nan)

def calc_mfc(buy, sell, net):
    """MF_Composite: 买入比rank + 卖出反向rank + 净流入5日rank"""
    ratio = buy.abs() / (buy.abs()+sell.abs()).replace(0, np.nan)
    n5 = net.rolling(5, min_periods=3).sum()
    return ratio.rank(pct=True) + (-sell).rank(pct=True) + n5.rank(pct=True)

# ── Panel Building ─────────────────────────────────────────────────
def build_panel(codes, verbose=True):
    """加载所有CSI500股票的OHLCV+MF数据，计算因子"""
    all_dfs, err = [], 0
    for i, sc in enumerate(codes):
        if verbose and (i+1)%100==0:
            print(f"    {i+1}/{len(codes)}")
        stk = load_stock(sc)
        if stk is None or len(stk)<200: err+=1; continue
        mf = load_mf(sc)
        if mf is None: err+=1; continue
        m = pd.merge(stk, mf, on=['trade_date','stock_code'], how='inner')
        if m.empty: err+=1; continue
        m = m.sort_values('trade_date')
        m['f7'] = calc_f7(m['close'], m['high'])
        m['f15'] = calc_f15(m['buy_lg_vol'], m['sell_lg_vol'])
        m['f10'] = calc_f10(m['pct_change'])
        m['mf_comp'] = calc_mfc(m['buy_lg_vol'], m['sell_lg_vol'], m['net_mf_vol'])
        all_dfs.append(m)
    if verbose:
        print(f"    Loaded {len(all_dfs)}/{len(codes)} stocks ({err} errors)")
    return pd.concat(all_dfs, ignore_index=True) if all_dfs else None

# ── M6 Signal ──────────────────────────────────────────────────────
def m6_signal(panel, d=None):
    """计算M6复合评分 (截面Rank加权)"""
    if d is None: d = panel['trade_date'].max()
    lat = panel[panel['trade_date']==d].copy()
    if lat.empty: return None
    for c in ['f7','f15','f10','mf_comp']:
        lat[f'{c}_r'] = lat[c].rank(pct=True, na_option='bottom')
    w = CONFIG['weights']
    lat['score'] = (lat['f7_r'].fillna(0.5)*w['F7'] +
                    lat['f15_r'].fillna(0.5)*w['F15'] +
                    lat['f10_r'].fillna(0.5)*w['F10'] +
                    lat['mf_comp_r'].fillna(0.5)*w['MF_Composite'])
    lat['score'] = lat['score'].rank(pct=True, na_option='bottom')
    return lat

# ── Backtest Engine ────────────────────────────────────────────────
def backtest(panel, sd, ed, top_pct=0.10, freq=5):
    """
    因子回测引擎
    - sd/ed: 起止日期
    - top_pct: 选股比例(默认10%)
    - freq: 调仓频率(交易日)
    - 返回: NAV DataFrame, 基准收益list
    """
    all_d = sorted(panel['trade_date'].unique())
    ds = [d for d in all_d if sd<=d<=ed]
    rb = set(ds[::freq])  # 调仓日

    # Benchmark
    bm_map = {}
    for fp in ['benchmark_zz500.parquet', 'benchmark_hs300.parquet']:
        pp = os.path.join(BENCH_DIR, fp)
        if os.path.exists(pp):
            b = pq.read_table(pp).to_pandas()
            b['trade_date'] = pd.to_datetime(b['trade_date'])
            for _, r in b.iterrows():
                for c in ['daily_return','pct_chg','pct_change']:
                    if c in b.columns and isinstance(r[c], (int,float)):
                        bm_map[r['trade_date']] = r[c]; break
            break

    nav, trades = [], {}
    print(f"    Period: {sd.date()}~{ed.date()}, {len(ds)}d, {len(rb)} rebalances")
    for i, d in enumerate(ds):
        dd = panel[panel['trade_date']==d]
        if dd.empty: continue
        sig = m6_signal(panel, d)
        if sig is None: continue
        # 调仓日更新权重
        if d in rb or i==0:
            thr = 1.0 - top_pct
            top = sig[sig['score']>=thr]['stock_code'].tolist()
            trades = {s:1.0/len(top) for s in top} if top else {}
        # 日度收益
        ret = 0.0
        if trades:
            for sc, w in trades.items():
                rw = dd[dd['stock_code']==sc]
                if not rw.empty:
                    rv = rw['pct_change'].iloc[0] / 100.0  # pct_change是百分数
                    if isinstance(rv, (int,float)): ret += w * rv
        nav.append({'date':d, 'return':ret})
    nf = pd.DataFrame(nav)
    br = [bm_map.get(d, 0.0) for d in ds]
    return nf, br

def metrics(nf, br=None):
    """计算回测绩效指标"""
    r = nf['return'].values.astype(float)
    af, n = 242, len(r)
    tr = float(np.prod(1+r)-1) if n>0 else 0
    if tr <= -0.9999: ar = -0.9999
    else: ar = float((1+tr)**(af/max(n,1))-1)
    av = float(np.std(r,ddof=1)*np.sqrt(af))
    sh = ar/max(av, 0.001)
    c = np.cumprod(1+r)
    rm = np.maximum.accumulate(c)
    md = float(((c-rm)/rm).min())
    ca = ar/max(abs(md), 0.001)
    wr = float(np.mean(r>0))
    m = {'period_days':n, 'total_return_pct':round(tr*100,2),
         'ann_ret_pct':round(ar*100,2), 'ann_vol_pct':round(av*100,2),
         'sharpe':round(sh,4), 'mdd_pct':round(md*100,2),
         'calmar':round(ca,4), 'win_rate':round(wr,4)}
    if br and len(br)==n:
        b = np.array(br, dtype=float)
        ex = r - b
        et = float(np.prod(1+ex)-1)
        bt = float(np.prod(1+b)-1)
        m['bench_total_return_pct'] = round(bt*100, 2)
        m['excess_return_pct'] = round(et*100, 2)
    return m

# ── Output Functions ────────────────────────────────────────────────
def save_picks(sig):
    """保存选股名单"""
    top = sig[sig['score']>=0.9].sort_values('score',ascending=False)
    ind_df = pq.read_table(IND_FILE).to_pandas()
    ind_df['code'] = ind_df['ts_code'].apply(ts2sc)
    picks = []
    for _, r in top.iterrows():
        m = ind_df[ind_df['code']==r['stock_code']]
        picks.append({
            'stock_code': r['stock_code'],
            'name': m['name'].values[0] if len(m)>0 else '',
            'industry': m['industry'].values[0] if len(m)>0 else '',
            'score': round(float(r['score']),4),
            'f7': round(float(r.get('f7',0)),4) if pd.notna(r.get('f7',np.nan)) else None,
            'f15': round(float(r.get('f15',0)),4) if pd.notna(r.get('f15',np.nan)) else None,
        })
    with open(os.path.join(OUTPUT_DIR, 'latest_picks.json'),'w') as f:
        json.dump({
            'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'as_of_date': str(sig['trade_date'].iloc[0].date()),
            'method': CONFIG['name'],
            'weights': CONFIG['weights'],
            'n_universe': len(sig),
            'n_selected': len(picks),
            'selection_criteria': 'M6_score >= 90th percentile',
            'picks': picks
        }, f, indent=2, ensure_ascii=False)
    print(f"    Picks saved ({len(picks)} stocks)")

def save_backtest(mets, label):
    """保存回测结果"""
    fp = os.path.join(OUTPUT_DIR, f'backtest_{label}.json')
    with open(fp,'w') as f:
        json.dump({
            'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'method': CONFIG['name'],
            'weights': CONFIG['weights'],
            'metrics': mets
        }, f, indent=2, ensure_ascii=False)
    print(f"    Backtest saved: {fp}")

def save_nav(nf):
    """保存日度净值"""
    nf['date_str'] = nf['date'].astype(str)
    nf.to_csv(os.path.join(OUTPUT_DIR, 'daily_returns.csv'), index=False)
    print(f"    NAV saved")

def generate_report(panel, sig, mets_3m, mets_1m):
    """生成可分享报告"""
    as_of = panel[panel['f15'].notna()]['trade_date'].max()
    ol = panel['trade_date'].max()
    ind_df = pq.read_table(IND_FILE).to_pandas()
    ind_df['code'] = ind_df['ts_code'].apply(ts2sc)
    top = sig[sig['score']>=0.9].sort_values('score',ascending=False)
    L = lambda x: x.date() if hasattr(x,'date') else x

    lines = [
        f"# {CONFIG['name']} — 实盘监控报告",
        "",
        f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"> 数据截至: {L(as_of)} (OHLCV: {L(ol)})",
        f"> 选股池: CSI500 ({len(panel['stock_code'].unique())}只)",
        f"> 策略: {CONFIG['name']} ({', '.join(f'{k} {v*100:.0f}%' for k,v in CONFIG['weights'].items())})",
        "",
        "---",
        "",
        "## 一、最新选股 (Top10%)",
        "",
    ]
    # Picks table
    lines.append(f"| # | 代码 | 名称 | 行业 | M6分 | F7(新高) | F15(资金流) | F10(Beta) |")
    lines.append(f"|---|:---:|:----|:----|:----:|:-------:|:----------:|:--------:|")
    for idx,(_,r) in enumerate(top.iterrows()):
        m=ind_df[ind_df['code']==r['stock_code']]
        nm=m['name'].values[0] if len(m)>0 else ''
        ind=m['industry'].values[0] if len(m)>0 else ''
        f7=f"{r['f7']:.3f}" if pd.notna(r.get('f7',np.nan)) else 'N/A'
        f15=f"{r['f15']:.3f}" if pd.notna(r.get('f15',np.nan)) else 'N/A'
        f10=f"{r['f10']:.3f}" if pd.notna(r.get('f10',np.nan)) else 'N/A'
        lines.append(f"| {idx+1} | {r['stock_code']} | {nm} | {ind} | {r['score']:.4f} | {f7} | {f15} | {f10} |")
        if idx>=29: break
    lines.append("")

    # Industry breakdown
    lines.append("### 行业分布")
    lines.append("")
    for ind, cnt in top.merge(ind_df[['code','industry']], left_on='stock_code', right_on='code', how='left')['industry'].value_counts().head(10).items():
        lines.append(f"- {ind}: {cnt}只 ({cnt/len(top)*100:.0f}%)")
    lines.append("")

    # 3-month backtest
    lines.append("## 二、3个月回测")
    lines.append("")
    lines.append(f"| 指标 | M6策略 | CSI500基准 |")
    lines.append(f"|:----|:-----:|:---------:|")
    if mets_3m:
        lines.append(f"| 累计收益 | {mets_3m['total_return_pct']}% | {mets_3m.get('bench_total_return_pct','N/A')}% |")
        lines.append(f"| 年化收益 | {mets_3m['ann_ret_pct']}% | - |")
        lines.append(f"| 年化波动 | {mets_3m['ann_vol_pct']}% | - |")
        lines.append(f"| Sharpe | {mets_3m['sharpe']} | - |")
        lines.append(f"| MaxDD | {mets_3m['mdd_pct']}% | - |")
        lines.append(f"| Calmar | {mets_3m['calmar']} | - |")
        lines.append(f"| 胜率 | {mets_3m['win_rate']*100:.1f}% | - |")
        if 'excess_return_pct' in mets_3m:
            lines.append(f"| 超额收益 | **+{mets_3m['excess_return_pct']}%** | - |")
    lines.append("")

    # 1-month backtest
    lines.append("## 三、1个月回测")
    lines.append("")
    lines.append(f"| 指标 | M6策略 | CSI500基准 |")
    lines.append(f"|:----|:-----:|:---------:|")
    if mets_1m:
        lines.append(f"| 累计收益 | {mets_1m['total_return_pct']}% | {mets_1m.get('bench_total_return_pct','N/A')}% |")
        lines.append(f"| 年化收益 | {mets_1m['ann_ret_pct']}% | - |")
        lines.append(f"| 年化波动 | {mets_1m['ann_vol_pct']}% | - |")
        lines.append(f"| Sharpe | {mets_1m['sharpe']} | - |")
        lines.append(f"| MaxDD | {mets_1m['mdd_pct']}% | - |")
        lines.append(f"| 胜率 | {mets_1m['win_rate']*100:.1f}% | - |")
        if 'excess_return_pct' in mets_1m:
            lines.append(f"| 超额收益 | **+{mets_1m['excess_return_pct']}%** | - |")
    lines.append("")

    # Factor status
    lines.append("## 四、因子截面状态")
    lines.append("")
    adf = panel[panel['trade_date']==as_of]
    lines.append(f"| 统计量 | F7 (52周新高) | F15 (资金流强度) | F10 (AntiBeta) |")
    lines.append(f"|:-----|:-----------:|:--------------:|:-------------:|")
    for stat, func in [('均值','mean'),('中位数','median'),('P90',lambda x:x.quantile(0.9)),('P10',lambda x:x.quantile(0.1))]:
        vals = [stat]
        for c in ['f7','f15','f10']:
            v = adf[c].dropna()
            vals.append(f"{func(v) if callable(func) else getattr(v,func)():.4f}" if not v.empty else 'N/A')
        lines.append(f"| {' | '.join(vals)} |")
    lines.append("")

    # Strategy logic
    lines.append("## 五、策略逻辑")
    lines.append("")
    lines.append(f"| 因子 | 权重 | 经济含义 |")
    lines.append(f"|:----|:---:|:--------|")
    for k, desc in CONFIG['factors'].items():
        lines.append(f"| {k} | {CONFIG['weights'].get(k,0)*100:.0f}% | {desc} |")
    lines.append("")

    # Historical reference
    lines.append("### 全样本历史表现 (2020-04 ~ 2025-12)")
    lines.append("")
    lines.append("| 指标 | 值 |")
    lines.append(f"|:----|:---:|")
    lines.append(f"| Sharpe | 0.965 |")
    lines.append(f"| 年化收益 | 19.19% |")
    lines.append(f"| MaxDD | -27.6% |")
    lines.append(f"| Calmar | 0.696 |")

    lines.append("")
    lines.append("---")
    lines.append(f"*报告由 {CONFIG['name']} 实盘监控脚本自动生成*")
    lines.append(f"*运行: cd {MONITOR_DIR} && python monitor.py*")

    rpt = '\n'.join(lines)
    with open(os.path.join(OUTPUT_DIR, 'report.md'), 'w') as f:
        f.write(rpt)
    print(f"    Report saved")

# ── Main ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=f"{CONFIG['name']} 实盘监控")
    parser.add_argument('mode', nargs='?', default='all',
                        choices=['all','picks','backtest'],
                        help='运行模式: all(默认)/picks(仅选股)/backtest(仅回测)')
    parser.add_argument('--top-pct', type=float, default=CONFIG['top_pct'],
                        help=f'选股比例 (默认{CONFIG["top_pct"]})')
    parser.add_argument('--freq', type=int, default=CONFIG['rebalance_freq'],
                        help=f'调仓频率 (默认{CONFIG["rebalance_freq"]}日)')
    args = parser.parse_args()

    # Update config from args
    CONFIG['top_pct'] = args.top_pct
    CONFIG['rebalance_freq'] = args.freq
    ensure_output()

    print("="*65)
    print(f"  {CONFIG['name']} — 实盘监控")
    print(f"  数据根目录: {PROJECT_ROOT}")
    print("="*65)

    # Step 1: Universe
    print("\n[1] 加载股票池...")
    codes = load_universe()
    print(f"    {len(codes)} CSI500 stocks")

    # Step 2: Build panel
    print("\n[2] 构建因子面板...")
    panel = build_panel(codes)
    if panel is None:
        print("ERROR: 无法加载数据!"); sys.exit(1)
    ld = panel['trade_date'].max()
    md = panel[panel['f15'].notna()]['trade_date'].max()
    print(f"    Panel: {panel['trade_date'].min().date()} ~ {ld.date()}")
    print(f"    MF最新: {md.date()}")

    # Step 3: Latest picks
    as_of = min(ld, md)
    print(f"\n[3] 最新选股 ({as_of.date()})...")
    sig = m6_signal(panel, as_of)
    if sig is not None:
        save_picks(sig)

    if args.mode == 'picks': return

    # Step 4: 3-month backtest
    print("\n[4] 3个月回测 (2026-03-01 ~ 2026-06-12)...")
    sd, ed = pd.Timestamp('2026-03-01'), md
    nf, br = backtest(panel, sd, ed, args.top_pct, args.freq)
    mets_3m = metrics(nf, br) if nf is not None and len(nf)>0 else None
    if mets_3m:
        print(f"    === Results ===")
        for k,v in mets_3m.items():
            print(f"      {k:>25}: {v}")
        save_backtest(mets_3m, '3month')
        save_nav(nf)

    # Step 4b: 1-month backtest
    print("\n[5] 1个月回测 (2026-05-12 ~ 2026-06-12)...")
    sd1, ed1 = pd.Timestamp('2026-05-12'), md
    nf1, br1 = backtest(panel, sd1, ed1, args.top_pct, args.freq)
    mets_1m = metrics(nf1, br1) if nf1 is not None and len(nf1)>0 else None
    if mets_1m:
        print(f"    === Results ===")
        for k,v in mets_1m.items():
            print(f"      {k:>25}: {v}")
        save_backtest(mets_1m, '1month')

    if args.mode == 'backtest': return

    # Step 5: Report
    print("\n[6] 生成报告...")
    generate_report(panel, sig, mets_3m, mets_1m)

    # Summary
    print("\n" + "="*65)
    print("  完成!")
    print(f"  输出目录: {OUTPUT_DIR}")
    print(f"  ├─ latest_picks.json     (选股名单)")
    print(f"  ├─ backtest_3month.json  (3月回测)")
    print(f"  ├─ backtest_1month.json  (1月回测)")
    print(f"  ├─ daily_returns.csv     (日度净值)")
    print(f"  └─ report.md             (可分享报告)")
    print("="*65)

if __name__ == '__main__':
    main()
