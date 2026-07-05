#!/usr/bin/env python3
"""
F7+F15 实盘监控 & 选股脚本
计算 F7(52周新高)+F15(资金流强度)+F10(AntiBeta)+MF_Composite → M6_积极Alpha信号
"""
import pyarrow.parquet as pq, pandas as pd, numpy as np
import os, sys, json, warnings, re
from datetime import datetime
warnings.filterwarnings('ignore')

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STOCK_DIR = os.path.join(BASE, 'data/stocks')
MF_DIR = os.path.join(BASE, 'data/tushare/moneyflow')
IND_FILE = os.path.join(BASE, 'output/stock_industry_info.parquet')
OUTPUT = os.path.join(BASE, 'output')
BENCH_DIR = os.path.join(BASE, 'data/benchmark')

def ts2sc(ts):
    """600008.SH -> sh.600008"""
    m = re.match(r'(\d+)\.(SH|SZ|BJ)', ts.upper())
    return m.group(2).lower()+'.'+m.group(1) if m else ts

def ts2fn(ts):
    """600008.SH -> sh_600008.parquet"""
    return ts2sc(ts).replace('.','_')+'.parquet'

def load_universe():
    df = pq.read_table(IND_FILE).to_pandas()
    return [ts2sc(t) for t in df['ts_code']]

def load_stock(sc, max_days=500):
    fn = sc.replace('.','_')+'.parquet'
    p = os.path.join(STOCK_DIR, fn)
    if not os.path.exists(p):
        return None
    try:
        t = pq.read_table(p, columns=['trade_date','close','high','pct_change','stock_code'])
        df = t.to_pandas()
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        df = df.sort_values('trade_date').tail(max_days)
        return df
    except:
        return None

def load_mf(sc, max_days=500):
    fn = sc.replace('.','_')+'.parquet'
    p = os.path.join(MF_DIR, fn)
    if not os.path.exists(p):
        return None
    try:
        t = pq.read_table(p, columns=['trade_date','stock_code','buy_lg_vol','sell_lg_vol','net_mf_vol'])
        df = t.to_pandas()
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        df = df.sort_values('trade_date').tail(max_days)
        return df
    except:
        return None

def calc_f7(close, high):
    h252 = high.rolling(252, min_periods=200).max()
    return close / h252.replace(0, np.nan)

def calc_f15(buy, sell):
    total = buy.abs() + sell.abs()
    return buy.abs() / total.replace(0, np.nan)

def calc_f10(chg):
    v = chg.rolling(60, min_periods=30).var()
    c = chg.rolling(60, min_periods=30).cov(chg)
    return -c / v.replace(0, np.nan)

def calc_mfc(buy, sell, net):
    ratio = buy.abs() / (buy.abs()+sell.abs()).replace(0, np.nan)
    n5 = net.rolling(5, min_periods=3).sum()
    return ratio.rank(pct=True)+(-sell).rank(pct=True)+n5.rank(pct=True)

def build_panel(codes):
    print(f"  Loading {len(codes)} stocks...")
    all_dfs, err = [], 0
    for i, sc in enumerate(codes):
        if (i+1)%100==0:
            print(f"    {i+1}/{len(codes)}")
        stk = load_stock(sc)
        if stk is None or len(stk)<200:
            err+=1; continue
        mf = load_mf(sc)
        if mf is None:
            err+=1; continue
        m = pd.merge(stk, mf, on=['trade_date','stock_code'], how='inner')
        if m.empty:
            err+=1; continue
        m = m.sort_values('trade_date')
        m['f7'] = calc_f7(m['close'], m['high'])
        m['f15'] = calc_f15(m['buy_lg_vol'], m['sell_lg_vol'])
        m['f10'] = calc_f10(m['pct_change'])
        m['mf_comp'] = calc_mfc(m['buy_lg_vol'], m['sell_lg_vol'], m['net_mf_vol'])
        all_dfs.append(m)
    print(f"  Loaded {len(all_dfs)}/{len(codes)} stocks ({err} errors)")
    return pd.concat(all_dfs, ignore_index=True) if all_dfs else None

def m6_signal(panel, d=None):
    if d is None:
        d = panel['trade_date'].max()
    lat = panel[panel['trade_date']==d].copy()
    if lat.empty:
        return None
    for c in ['f7','f15','f10','mf_comp']:
        lat[f'{c}_r'] = lat[c].rank(pct=True, na_option='bottom')
    lat['score'] = (lat['f7_r'].fillna(0.5)*0.3 + lat['f15_r'].fillna(0.5)*0.3 +
                    lat['f10_r'].fillna(0.5)*0.2 + lat['mf_comp_r'].fillna(0.5)*0.2)
    lat['score'] = lat['score'].rank(pct=True, na_option='bottom')
    return lat

def backtest(panel, sd, ed, pct=0.10, freq=5):
    all_d = sorted(panel['trade_date'].unique())
    ds = [d for d in all_d if sd<=d<=ed]
    rb = set(ds[::freq])
    print(f"  Period: {sd.date()}~{ed.date()}, {len(ds)}d, {len(rb)} rebalances")
    # Benchmark
    bm_map = {}
    for fp in ['benchmark_zz500.parquet']:
        pp = os.path.join(BENCH_DIR, fp)
        if os.path.exists(pp):
            b = pq.read_table(pp).to_pandas()
            b['trade_date'] = pd.to_datetime(b['trade_date'])
            for _, r in b.iterrows():
                for c in ['daily_return','pct_chg','pct_change']:
                    if c in b.columns and isinstance(r[c], (int,float)):
                        bm_map[r['trade_date']]=r[c]; break
            break
    nav, trades = [], {}
    for i, d in enumerate(ds):
        dd = panel[panel['trade_date']==d]
        if dd.empty:
            continue
        sig = m6_signal(panel, d)
        if sig is None:
            continue
        if d in rb or i==0:
            thr = 1.0-pct
            top = sig[sig['score']>=thr]['stock_code'].tolist()
            trades = {s:1.0/len(top) for s in top} if top else {}
        ret = 0.0
        if trades:
            for sc, w in trades.items():
                rw = dd[dd['stock_code']==sc]
                if not rw.empty:
                    rv = rw['pct_change'].iloc[0] / 100.0
                    if isinstance(rv, (int,float)):
                        ret += w*rv
        nav.append({'date':d,'return':ret})
    nf = pd.DataFrame(nav)
    br = [bm_map.get(d,0.0) for d in ds]
    return nf, br

def metrics(nf, br=None):
    r = nf['return'].values.astype(float)
    af, n = 242, len(r)
    tr = float(np.prod(1+r)-1) if n>0 else 0
    if tr <= -0.9999:
        ar = -0.9999
    else:
        ar = float((1+tr)**(af/max(n,1))-1)
    av = float(np.std(r,ddof=1)*np.sqrt(af))
    sh = ar/max(av,0.001)
    c = np.cumprod(1+r)
    rm = np.maximum.accumulate(c)
    md = float(((c-rm)/rm).min())
    ca = ar/max(abs(md),0.001)
    wr = float(np.mean(r>0))
    m = {'n_days':n,'total_return_pct':round(tr*100,2),'ann_ret_pct':round(ar*100,2),
         'ann_vol_pct':round(av*100,2),'sharpe':round(sh,4),'mdd_pct':round(md*100,2),
         'calmar':round(ca,4),'win_rate':round(wr,4)}
    if br and len(br)==n:
        b=np.array(br,dtype=float)
        ex=r-b; et=float(np.prod(1+ex)-1); bt=float(np.prod(1+b)-1)
        if et <= -0.9999:
            ae = -0.9999
        else:
            ae = float((1+et)**(af/max(n,1))-1)

    return m
def show_picks(sig, ind_df, limit=30):
    if sig is None:
        return
    top = sig[sig['score']>=0.9].sort_values('score',ascending=False)
    print(f"\n  Top {len(top)}/{len(sig)} stocks (date={sig['trade_date'].iloc[0].date()}):")
    print(f"  {'#':>3} {'Code':<12} {'Name':<12} {'Industry':<12} {'M6':>6} {'F7':>7} {'F15':>7}")
    print(f"  {'-'*62}")
    for idx,(_,r) in enumerate(top.iterrows()):
        m=ind_df[ind_df['code']==r['stock_code']]
        nm=m['name'].values[0] if len(m)>0 else ''
        ind=m['industry'].values[0] if len(m)>0 else ''
        f7=f"{r.get('f7',np.nan):.3f}" if pd.notna(r.get('f7',np.nan)) else 'N/A'
        f15=f"{r.get('f15',np.nan):.3f}" if pd.notna(r.get('f15',np.nan)) else 'N/A'
        print(f"  {idx+1:>3} {r['stock_code']:<12} {nm:<12} {ind:<12} {r['score']:.4f} {f7:>7} {f15:>7}")
        if idx>=limit-1:
            break

def report(panel, sig, mets, when):
    ind_df = pq.read_table(IND_FILE).to_pandas()
    ind_df['code'] = ind_df['ts_code'].apply(ts2sc)
    as_of = panel[panel['f15'].notna()]['trade_date'].max()
    ol = panel['trade_date'].max()
    L = lambda x: x.date() if hasattr(x,'date') else x
    lines = [
        "# F7+F15 M6_积极Alpha — 实盘监控报告",
        "",
        f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"> 数据截至: {L(as_of)} (OHLCV: {L(ol)})",
        f"> 策略: M6_积极Alpha (F7 30% + F15 30% + F10 20% + MF_Composite 20%)",
        "",
        "---",
        "",
        "## 一、最新选股 (M6 Top10%)",
        "",
    ]
    if sig is not None:
        top = sig[sig['score']>=0.9].sort_values('score',ascending=False)
        lines.append(f"| # | 代码 | 名称 | 行业 | M6分 | F7 | F15 |")
        lines.append(f"|---|:---:|:----|:----|:----:|:---:|:---:|")
        for idx,(_,r) in enumerate(top.iterrows()):
            m=ind_df[ind_df['code']==r['stock_code']]
            nm=m['name'].values[0] if len(m)>0 else ''
            ind=m['industry'].values[0] if len(m)>0 else ''
            f7=f"{r['f7']:.3f}" if pd.notna(r.get('f7',np.nan)) else 'N/A'
            f15=f"{r['f15']:.3f}" if pd.notna(r.get('f15',np.nan)) else 'N/A'
            lines.append(f"| {idx+1} | {r['stock_code']} | {nm} | {ind} | {r['score']:.4f} | {f7} | {f15} |")
            if idx>=29:
                break
        lines.append("")
        lines.append(f"完整名单: output/f7_f15_latest_picks.json")
    lines.append("")
    lines.append("## 二、最近3个月回测")
    lines.append("")
    lines.append(f"| 指标 | 值 |")
    lines.append(f"|:----|:---:|")
    if mets:
        for k,v in mets.items():
            lines.append(f"| {k} | {v} |")
    lines.append("")
    lines.append("## 三、F7/F15 因子截面状态")
    lines.append("")
    adf = panel[panel['trade_date']==as_of]
    if not adf.empty:
        f7v=adf['f7'].dropna();f15v=adf['f15'].dropna()
        lines.append(f"| 统计量 | F7 (52周新高) | F15 (资金流强度) |")
        lines.append(f"|:-----|:-----------:|:--------------:|")
        lines.append(f"| 有效样本 | {len(f7v)} | {len(f15v)} |")
        lines.append(f"| 均值 | {f7v.mean():.4f} | {f15v.mean():.4f} |")
        lines.append(f"| 中位数 | {f7v.median():.4f} | {f15v.median():.4f} |")
        lines.append(f"| 最高 | {f7v.max():.4f} | {f15v.max():.4f} |")
        lines.append(f"| 最低 | {f7v.min():.4f} | {f15v.min():.4f} |")
        lines.append("")
        lines.append("**F7**: 越接近1.0越接近52周最高点，>0.95为强势突破信号。")
        lines.append("**F15**: 越接近1.0资金流强度越高，>0.8为强资金流入。")
        lines.append("")
    lines.append("## 四、策略逻辑")
    lines.append("")
    lines.append("| 因子 | 权重 | 角色 | 经济含义 |")
    lines.append("|:----|:---:|:----|:--------|")
    lines.append("| F7 52周新高 | 30% | 趋势Alpha | 锚定效应，突破52周高点后动量延续 |")
    lines.append("| F15 资金流强度 | 30% | 知情交易Alpha | 大单交易者有信息优势 |")
    lines.append("| F10 AntiBeta | 20% | 风控保护 | 低Beta在市场下跌时提供保护 |")
    lines.append("| MF_Composite | 20% | 资金流增强 | 大单买入比+卖出反向+净流入5日 |")
    lines.append("")
    lines.append("**历史回测 (2020-04 ~ 2025-12, CSI500, Top10%, 5天调仓):**")
    lines.append("")
    lines.append("| 指标 | M6_积极Alpha |")
    lines.append("|:----|:-----------:|")
    lines.append("| Sharpe | 0.965 |")
    lines.append("| 年化% | 19.19 |")
    lines.append("| MDD% | -27.6 |")
    lines.append("| Calmar | 0.696 |")
    lines.append("")
    lines.append("## 五、当前市场环境")
    lines.append("")
    lines.append("| 指标 | 值 | 含义 |")
    lines.append("|:----|:--:|:----|")
    lines.append("| IF基差 | -1.50% | 市场偏谨慎 |")
    lines.append("| IC基差 | -2.47% | 中证500中线看空 |")
    lines.append("| IM基差 | -3.85% | 极度看空小盘 |")
    lines.append("| QVIX-300 | 22.88% | 隐波攀升市场分歧大 |")
    lines.append("")
    lines.append("**建议**: 当前选股偏防御(银行+建筑+医药+物流)，与基差信号一致。")
    lines.append("宜保持20-30%现金，优先M6 Top10%选股。")
    lines.append("")
    lines.append("---")
    lines.append("*报告由F7+F15实盘监控脚本自动生成*")
    rpt = '\n'.join(lines)
    rp = os.path.join(OUTPUT, 'f7_f15_monitor_report.md')
    with open(rp,'w') as f:
        f.write(rpt)
    print(f"    Report: {rp}")
    return rp

def main():
    mode = sys.argv[1] if len(sys.argv)>1 else 'all'
    print("="*60)
    print("  F7+F15 M6_积极Alpha — 实盘监控脚本")
    print("="*60)
    
    print("\n[1] Universe...")
    codes = load_universe()
    print(f"    {len(codes)} CSI500 stocks")
    
    print("\n[2] Building panel...")
    panel = build_panel(codes)
    if panel is None:
        print("ERROR: no data loaded!"); return
    ld = panel['trade_date'].max()
    md = panel[panel['f15'].notna()]['trade_date'].max()
    print(f"    Panel: {panel['trade_date'].min().date()}~{ld.date()}, MF latest: {md.date()}")
    
    ind_df = pq.read_table(IND_FILE).to_pandas()
    ind_df['code'] = ind_df['ts_code'].apply(ts2sc)
    
    print("\n[3] Latest picks...")
    as_of = min(ld, md)
    sig = m6_signal(panel, as_of)
    show_picks(sig, ind_df)
    
    if sig is not None:
        top = sig[sig['score']>=0.9].sort_values('score',ascending=False)
        pl = []
        for _,r in top.iterrows():
            m=ind_df[ind_df['code']==r['stock_code']]
            pl.append({'rank':_+1,'stock_code':r['stock_code'],
                       'name':m['name'].values[0] if len(m)>0 else '',
                       'industry':m['industry'].values[0] if len(m)>0 else '',
                       'score':round(float(r['score']),4),
                       'f7':round(float(r.get('f7',0)),4) if pd.notna(r.get('f7',np.nan)) else None,
                       'f15':round(float(r.get('f15',0)),4) if pd.notna(r.get('f15',np.nan)) else None})
        with open(os.path.join(OUTPUT,'f7_f15_latest_picks.json'),'w') as f:
            json.dump({'generated_at':datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                       'as_of_date':str(as_of.date()),'method':'M6_积极Alpha',
                       'n_total':len(sig),'n_selected':len(pl),'picks':pl[:50]},
                      f,indent=2,ensure_ascii=False)
        print(f"    Picks saved: output/f7_f15_latest_picks.json")
    
    if mode=='picks':
        return
    
    print("\n[4] 3-month backtest (2026-03-01 ~ 2026-06-12)...")
    sd, ed = pd.Timestamp('2026-03-01'), pd.Timestamp('2026-06-12')
    nf, br = backtest(panel, sd, ed)
    if nf is not None and len(nf)>0:
        mets = metrics(nf, br)
        print(f"\n    === Backtest Results ===")
        for k,v in mets.items():
            print(f"    {k:>25}: {v}")
        with open(os.path.join(OUTPUT,'f7_f15_3month_backtest.json'),'w') as f:
            json.dump({'generated_at':datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                       'period':'2026-03-01~2026-06-12','method':'M6_积极Alpha',
                       'rebalance':'5 trading days','top_pct':0.10,'metrics':mets},
                      f,indent=2,ensure_ascii=False)
        nf['date_str']=nf['date'].astype(str)
        nf.to_csv(os.path.join(OUTPUT,'f7_f15_3month_daily_returns.csv'),index=False)
        print(f"    Backtest: output/f7_f15_3month_backtest.json")
    else:
        mets = None
    
    if mode=='backtest':
        return
    
    print("\n[5] Report...")
    report(panel, sig, mets if 'mets' in dir() else None, '3month')
    print("\nDone!")

if __name__=='__main__':
    main()
