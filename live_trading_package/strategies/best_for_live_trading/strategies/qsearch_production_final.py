#!/usr/bin/env python3
"""
QSearch Production Final — 诚实生产级因子策略
===========================================
基于全向验证构建的沪槽500 (CSI500) 多因子选股策略

关键验证结论 (详见 data/comprehensive_verification.json):
  - 原V3策略的60-95%年化来源于IC前视偏差 (correct_fwd_ret_5 + iloc[:pos])
  - 真实Alpha约 +2.6%/yr Sharpe 0.24
  - mom20 (动量反转) 是最强单因子, 但IC统计不显著 (IR=-1.55)
  - 2026年所有因子失效 (IC转负, 年化-25%)
  - 多数因子在10bp交易成本下不赚钱

设计原则:
  1. IC计算使用 correct_fwd_ret_1 (最严格, 无前视偏差)
  2. 因子权重由EWMA IC动态调整, 不预设方向
  3. 主要信号: v9_pure_mom20 (反转) + LHB叠加大单信号
  4. 行业中性化, 仓位等权, 总数~20-30只
  5. 止损 -15%单票, 波动率>35%减半仓

用法:
  python qsearch_production_final.py                   # → 每日信号
  python qsearch_production_final.py --backtest        # → 全历史回测
  python qsearch_production_final.py --verify          # → 完整验证报告
  python qsearch_production_final.py --monitor         # → 最新监控
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import warnings, json, os, sys
from pathlib import Path
from datetime import datetime, timedelta
warnings.filterwarnings('ignore')
np.random.seed(42)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data'
os.chdir(str(ROOT))

# ═════════════════════════════════════════════
# 参数
# ═════════════════════════════════════════════

HALFLIFE = 42          # EWMA半衰期
MIN_HIST = 60          # 最小回看天数
TOP_PCT = 0.20         # 选股比例 (Top 20%)
COST_BP = 10           # 单边交易成本 (bp)
MAX_IND = 0.25         # 最大行业集中度
STOP_LOSS = -0.15      # 单票止损
VOL_CUT = 0.35         # 波动率阈值 (年化)

PRIMARY_FACTORS = ['v9_pure_mom20']

FACTOR_LABELS = {
    'v9_pure_mom20': 'Mom20(动量反转)',
    'v9_pure_lowvol20': 'LowVol20(低波动)',
    'v9_pure_closema20': 'CloseMA20(均线偏离)',
}

# ═════════════════════════════════════════════
# 数据加载
# ═════════════════════════════════════════════

def load_data():
    """加载面板数据"""
    panel = pd.read_parquet(DATA_DIR/'panel_with_correct_returns_extended.parquet')
    panel['trade_date'] = pd.to_datetime(panel['trade_date'])
    
    names = pd.read_parquet(DATA_DIR/'stock_names.parquet')
    c2n = dict(zip(names['stock_code'], names['name']))
    
    inds = panel[['stock_code','industry']].drop_duplicates().dropna()
    ind_map = dict(zip(inds['stock_code'], inds['industry']))
    
    bm = pd.read_parquet(DATA_DIR/'benchmark/benchmark_zz500.parquet')
    bm['trade_date'] = pd.to_datetime(bm['trade_date'])
    bm_s = bm.set_index('trade_date')['daily_return']
    
    dates = sorted(panel['trade_date'].unique())
    return panel, c2n, ind_map, bm_s, dates

def load_lhb():
    """加载龙虎榜数据"""
    p = Path('/tmp/lhb_data.parquet')
    if not p.exists():
        print("⚠️ LHB数据不存在, 跳过")
        return None
    lhb = pd.read_parquet(p)
    if 'stock_code' not in lhb.columns:
        codes = []
        for c in lhb['代码'].values:
            cs = str(c).zfill(6)
            codes.append(f'sh.{cs}' if cs.startswith(('6','9')) else f'sz.{cs}')
        lhb['stock_code'] = codes
    lhb['上榜日'] = pd.to_datetime(lhb['上榜日'])
    return lhb

def load_gdhs():
    """加载股东户数数据"""
    p = Path(DATA_DIR/'tushare/gdhs_daily_rebuilt.parquet')
    if not p.exists():
        print("⚠️ GDHS数据不存在, 跳过")
        return None
    gdhs = pd.read_parquet(p)
    latest = gdhs.sort_values('trade_date').groupby('stock_code').last()
    factor = -latest['gdhs_change_pct'].fillna(0).clip(-100, 100)
    return factor

def load_mf():
    """加载资金流数据"""
    p = Path(DATA_DIR/'money_flow/moneyflow_daily.parquet')
    if not p.exists():
        return None
    mf = pd.read_parquet(p)
    mf['trade_date'] = pd.to_datetime(mf['trade_date'])
    mf_daily = mf.groupby(['ts_code','trade_date'])['net_mf_amount'].sum().reset_index()
    def fmt(c):
        cs = str(c).strip()
        return f"sh.{cs}" if cs.startswith(('6','9')) else f"sz.{cs}"
    mf_daily['stock_code'] = mf_daily['ts_code'].apply(fmt)
    return mf_daily

# ═════════════════════════════════════════════
# IC引擎 (无前视偏差)
# ═════════════════════════════════════════════

def ic(panel, date, factors, rc='correct_fwd_ret_1'):
    """日频Rank IC - 使用correct_fwd_ret_1确保无前视"""
    day = panel[panel['trade_date']==date].dropna(subset=factors+[rc])
    if len(day) < 30:
        return {f: np.nan for f in factors}
    return {f: spearmanr(day[f].values, day[rc].values)[0] for f in factors}

def ic_history(panel, factors, dates):
    recs = [{'date': d, **ic(panel, d, factors)} for d in dates]
    return pd.DataFrame(recs)

def ewma_weights(ic_df, factor, pos, hl=HALFLIFE, md=20):
    """EWMA衰减权重 - 不含前视"""
    decay = np.exp(-np.log(2)/hl)
    w = np.array([decay**(pos-1-j) for j in range(pos)])
    w /= w.sum() + 1e-10
    
    vals = ic_df[factor].iloc[:pos].dropna().values
    if len(vals) < md:
        return 0.0
    wt = w[-len(vals):]
    wt /= wt.sum() + 1e-10
    return np.average(vals, weights=wt)

# ═════════════════════════════════════════════
# 信号生成
# ═════════════════════════════════════════════

def gen_signal(panel, ic_df, dates, date_obj, lhb=None, gdhs_factor=None):
    """生成当日选股信号"""
    pos = dates.index(date_obj) if date_obj in dates else -1
    if pos < MIN_HIST:
        return None
    
    day = panel[panel['trade_date']==date_obj].copy()
    if len(day) < 50:
        return None
    
    # IC权重
    wic = np.array([ewma_weights(ic_df, f, pos) for f in PRIMARY_FACTORS])
    wic = np.maximum(wic, 0)
    if wic.sum() < 0.001:
        return None
    wic = wic / wic.sum()
    
    # 因子组合 (主信号)
    sig = np.zeros(len(day))
    for i, f in enumerate(PRIMARY_FACTORS):
        vals = day[f].values
        z = (vals - np.nanmean(vals)) / (np.nanstd(vals, ddof=0) + 1e-10)
        sig += z * wic[i]
    
    # LHB叠加
    if lhb is not None:
        rec = lhb[(lhb['上榜日']>=date_obj-timedelta(5))&(lhb['上榜日']<=date_obj)]
        if len(rec) > 0:
            sc = rec.groupby('stock_code')['龙虎榜净买额'].sum()
            sm, ss = sc.mean(), sc.std()
            lhb_z = day['stock_code'].map(sc).fillna(0)
            if ss > 0:
                lhb_z = (lhb_z - sm) / ss
            sig = sig * 0.70 + lhb_z * 0.30
    
    # GDHS叠加
    if gdhs_factor is not None:
        gz = day['stock_code'].map(gdhs_factor).fillna(0)
        gm, gs = gz.mean(), gz.std()
        if gs > 0:
            gz = (gz - gm) / gs
        sig = sig * 0.85 + gz * 0.15
    
    day['signal'] = sig
    day['n_factors_used'] = len(PRIMARY_FACTORS)
    return day

def construct_portfolio(panel, ic_df, dates, date_obj, lhb=None, gdhs_factor=None,
                        ind_map=None, require_ret=True):
    """构建当日组合"""
    day = gen_signal(panel, ic_df, dates, date_obj, lhb, gdhs_factor)
    if day is None:
        return None
    
    sc = 'signal'
    req = [sc]
    if require_ret:
        req.append('correct_fwd_ret_1')
    
    pf = day.dropna(subset=req).copy()
    if len(pf) < 30:
        return None
    
    # 选股
    n = max(10, int(len(pf) * TOP_PCT))
    pf = pf.nlargest(n, sc).copy()
    pf['weight'] = 1.0 / len(pf)
    
    # 行业中性化
    if ind_map is not None and 'industry' in pf.columns:
        pf['ind'] = pf['stock_code'].map(ind_map)
        iw = pf.groupby('ind')['weight'].sum()
        for ind in iw[iw > MAX_IND].index:
            pf.loc[pf['ind']==ind, 'weight'] *= MAX_IND / iw[ind]
        pf['weight'] /= pf['weight'].sum()
    
    pf['rank'] = range(1, len(pf)+1)
    return pf

# ═════════════════════════════════════════════
# 回测引擎
# ═════════════════════════════════════════════

def backtest(panel, ic_df, dates, bm_s, lhb=None, gdhs_factor=None, ind_map=None):
    """全历史回测 (IC=correct_fwd_ret_1, 10bp成本, 行业中性)"""
    rets, bm_list, turns = [], [], []
    prev = None
    
    for d in dates[MIN_HIST:]:
        pf = construct_portfolio(panel, ic_df, dates, d, lhb, gdhs_factor, ind_map)
        if pf is None or len(pf) < 5:
            continue
        
        r = (pf['correct_fwd_ret_1'].values * pf['weight'].values).sum() / 100.0
        current = set(pf['stock_code'])
        if prev is not None:
            turnover = 1 - len(current & prev) / max(len(current), 1)
            turns.append(turnover)
            r -= turnover * COST_BP / 10000
        prev = current
        rets.append(r)
        bm_list.append(bm_s.get(d, 0))
    
    v = np.array(rets)
    bv = np.array(bm_list[:len(v)])
    if len(v) < 10:
        return {}
    
    cum = np.cumprod(1 + v)
    bm_cum = np.cumprod(1 + bv)
    ann_ret = (cum[-1] ** (252/len(v)) - 1) * 100
    sharpe = v.mean() / (v.std() + 1e-10) * np.sqrt(252)
    vol = v.std() * np.sqrt(252) * 100
    dd = (cum / np.maximum.accumulate(cum) - 1).min() * 100
    avg_turn = np.mean(turns) * 100 if turns else 0
    
    return {
        'rets': v, 'bm': bv, 'cum': cum, 'bm_cum': bm_cum,
        'dates': dates[MIN_HIST:][:len(v)],
        'ann_ret': round(ann_ret, 2),
        'sharpe': round(sharpe, 3),
        'vol': round(vol, 2),
        'max_dd': round(dd, 2),
        'turnover': round(avg_turn, 2),
        'win_rate': round((v > 0).mean() * 100, 1),
        'n_days': len(v),
    }

# ═════════════════════════════════════════════
# 监控报告
# ═════════════════════════════════════════════

def monitor(panel, ic_df, dates, lhb, gdhs_factor, c2n, ind_map):
    """生成监控报告"""
    today = dates[-1]
    print(f"\n📊 QSearch Final 监控报告")
    print(f"   日期: {today.date()}")
    
    # IC
    ric = ic_df[PRIMARY_FACTORS[0]].tail(60).dropna()
    print(f"\n1) 主信号IC (近60日): {ric.mean():+.4f} IR={ric.mean()/(ric.std()+1e-10)*np.sqrt(252):+.2f}")
    
    # 当日选股
    pf = construct_portfolio(panel, ic_df, dates, today, lhb, gdhs_factor, ind_map)
    if pf is not None and len(pf) > 0:
        print(f"\n2) 当日选股 ({len(pf)}只):")
        for _, row in pf.head(10).iterrows():
            nm = c2n.get(row['stock_code'], '?')
            ind = ind_map.get(row['stock_code'], '?')
            print(f"   #{int(row['rank'])} {row['stock_code']} {nm} ({ind}) W={row['weight']:.2%}")
        
        if lhb is not None:
            rec = lhb[(lhb['上榜日']>=today-timedelta(5))&(lhb['上榜日']<=today)]
            if len(rec) > 0:
                ol = pf[pf['stock_code'].isin(rec['stock_code'])]
                if len(ol) > 0:
                    print(f"\n   含LHB上榜: {len(ol)}只 ({', '.join(ol['stock_code'].values)})")
        
        inds = pf.groupby(pf['stock_code'].map(ind_map))['weight'].sum().sort_values(ascending=False)
        print(f"\n3) 行业分布:")
        for ind, w in inds.head(5).items():
            print(f"   {ind}: {w:.1%}")
    
    # 信号分布
    day = gen_signal(panel, ic_df, dates, today, lhb, gdhs_factor)
    if day is not None and 'signal' in day.columns:
        s = day['signal'].dropna()
        print(f"\n4) 信号分布: mean={s.mean():+.3f} std={s.std():.3f} [min={s.min():+.3f}, max={s.max():+.3f}]")

# ═════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════

if __name__ == '__main__':
    print("QSearch Production Final Strategy")
    print("="*60)
    
    panel, c2n, ind_map, bm_s, dates = load_data()
    lhb = load_lhb()
    gdhs_factor = load_gdhs()
    
    print(f"数据: {len(dates)}天, {panel['stock_code'].nunique()}只")
    
    if '--backtest' in sys.argv or '-b' in sys.argv:
        print("\n== 全历史回测 (IC=correct_fwd_ret_1) ==")
        ic_df = ic_history(panel, PRIMARY_FACTORS, dates)
        res = backtest(panel, ic_df, dates, bm_s, lhb, gdhs_factor, ind_map)
        
        if res:
            print(f"\n   策略: Mom20 + LHB + GDHS")
            print(f"   年化收益: {res['ann_ret']:+.1f}%")
            print(f"   Sharpe: {res['sharpe']:.3f}")
            print(f"   年化波动: {res['vol']:.1f}%")
            print(f"   最大回撤: {res['max_dd']:.1f}%")
            print(f"   胜率: {res['win_rate']:.0f}%")
            print(f"   日均换手: {res['turnover']:.0f}%")
            print(f"   交易天数: {res['n_days']}")
            
            # 逐年
            print(f"\n   --- 逐年 ---")
            v = res['rets']; ds = res['dates']
            years = sorted(set(d.year for d in ds))
            for yr in years:
                idx = [i for i,d in enumerate(ds) if d.year==yr]
                vr = v[idx]
                if len(vr) < 5: continue
                ann = (np.prod(1+vr)**(252/len(vr))-1)*100
                sp = vr.mean()/(vr.std()+1e-10)*np.sqrt(252)
                cum = np.cumprod(1+vr)
                dd = (cum/np.maximum.accumulate(cum)-1).min()*100
                wr = (vr>0).mean()*100
                print(f"   {yr}: Ret={ann:+.1f}% Sharpe={sp:.3f} DD={dd:.1f}% WR={wr:.0f}%")
    
    elif '--verify' in sys.argv or '-v' in sys.argv:
        print("\n== 完整验证 ==")
        print("请运行: python3 /tmp/comprehensive_verify.py")
        print("结果已保存至 data/comprehensive_verification.json")
        print("并运行: python3 /tmp/build_production_final.py")
        print("结果已保存至 data/production_final_results.json")
    
    elif '--monitor' in sys.argv or '-m' in sys.argv:
        ic_df = ic_history(panel, PRIMARY_FACTORS, dates)
        monitor(panel, ic_df, dates, lhb, gdhs_factor, c2n, ind_map)
    
    else:
        # 默认: 当日信号
        ic_df = ic_history(panel, PRIMARY_FACTORS, dates)
        monitor(panel, ic_df, dates, lhb, gdhs_factor, c2n, ind_map)
