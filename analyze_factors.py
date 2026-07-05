"""Full factor analysis: IC/IR, backtests, economics."""
import numpy as np, pandas as pd, os, json, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')

ROOT = '/Users/yuping/Downloads/git/qsearch'
OUT = os.path.join(ROOT, 'output', 'new_factor_mining')
panel_ext = pd.read_parquet(os.path.join(OUT, 'panel_with_new_factors.parquet'))

# Factor configs (same as before for naming/description)
configs = []
for w in ['1d','2d','3d','5d','10d','20d','60d']:
    configs.append({'n':f'mom_{w}','c':f'pa_ret_{w}','up':True,'d':f'动量{w}'})
    configs.append({'n':f'rev_{w}','c':f'pa_ret_{w}','up':False,'d':f'反转{w}'})
for w in ['3d','5d','10d','20d']:
    configs.append({'n':f'mom_lin_{w}','c':f'pa_ret_lin_{w}','up':True,'d':f'线性加权动量{w}'})
    configs.append({'n':f'mom_exp_{w}','c':f'pa_ret_exp_{w}','up':True,'d':f'指数加权动量{w}'})
    configs.append({'n':f'rev_lin_{w}','c':f'pa_ret_lin_{w}','up':False,'d':f'线性加权反转{w}'})
    configs.append({'n':f'rev_exp_{w}','c':f'pa_ret_exp_{w}','up':False,'d':f'指数加权反转{w}'})
for w in ['5d','10d','20d','60d']:
    configs.append({'n':f'r_vol_{w}','c':f'pa_vol_{w}','up':True,'d':f'高波动{w}'})
    configs.append({'n':f'r_low_vol_{w}','c':f'pa_vol_{w}','up':False,'d':f'低波动{w}'})
for a,b in [('3d','1d'),('5d','3d'),('5d','20d'),('10d','20d'),('3d','20d')]:
    configs.append({'n':f'r_accel_{a}_{b}','c':f'pa_accel_{a}_{b}','up':True,'d':f'加速{a}/{b}'})
    configs.append({'n':f'r_decel_{a}_{b}','c':f'pa_accel_{a}_{b}','up':False,'d':f'减速{a}/{b}'})
for wr,wv in [('3d','5d'),('5d','10d'),('10d','20d'),('20d','20d')]:
    configs.append({'n':f'risk_mom_{wr}_{wv}','c':f'pa_risk_mom_{wr}_{wv}','up':True,'d':f'风险调整动量{wr}/{wv}'})
    configs.append({'n':f'r_retXvol_{wr}_{wv}','c':f'pa_retXvol_{wr}_{wv}','up':True,'d':f'高波高收{wr}×{wv}'})
    configs.append({'n':f'r_revXvol_{wr}_{wv}','c':f'pa_retXvol_{wr}_{wv}','up':False,'d':f'高波反转{wr}×{wv}'})
for w in ['5d','10d','20d']:
    configs.append({'n':f'r_pos_pct_{w}','c':f'pa_pos_pct_{w}','up':True,'d':f'上涨占比{w}'})
    configs.append({'n':f'r_neg_pct_{w}','c':f'pa_pos_pct_{w}','up':False,'d':f'下跌占比{w}'})

cfg_map = {c['n']:c for c in configs}

# ═══ IC EVAL ═══
print("="*70)
print("IC/IR 评估")
print("="*70)

def ic(panel, sig, ret='correct_fwd_ret_1', min_n=30):
    ics = []
    for d,g in panel.groupby('trade_date'):
        sub = g.dropna(subset=[sig, ret])
        if len(sub) < min_n: continue
        ic_v,_ = spearmanr(sub[sig], sub[ret])
        if not np.isnan(ic_v): ics.append(ic_v)
    if not ics: return {}
    a = np.array(ics)
    return {'ic':round(a.mean(),5),'ir':round(a.mean()/(a.std()+1e-10),4),'win':round((a>0).mean()*100,1),'n':len(a)}

# Forward 1-day IC
print("\n── 未来1日 IC/IR 排名 ──")
print(f"{'因子':25s} {'IC':9s} {'IR':8s} {'胜率':5s} {'天数':5s}  说明")
print("-"*85)
results_1d = []
for cfg in configs:
    r = ic(panel_ext, cfg['n'], 'correct_fwd_ret_1')
    if r: results_1d.append({'factor':cfg['n'],**r,'desc':cfg['d']})
results_1d.sort(key=lambda x: x['ir'], reverse=True)

for r in results_1d[:30]:
    print(f"{r['factor']:25s} {r['ic']:+8.5f} {r['ir']:+7.4f} {r['win']:5.1f}% {r['n']:4d}  {r['desc']}")

# Forward 5-day IC
print("\n\n── 未来5日 IC/IR 排名 (前20) ──")
print(f"{'因子':25s} {'IC':9s} {'IR':8s} {'胜率':5s}  说明")
print("-"*80)
results_5d = []
for cfg in configs:
    r = ic(panel_ext, cfg['n'], 'correct_fwd_ret_5')
    if r: results_5d.append({'factor':cfg['n'],**r,'desc':cfg['d']})
results_5d.sort(key=lambda x: x['ir'], reverse=True)

for r in results_5d[:20]:
    print(f"{r['factor']:25s} {r['ic']:+8.5f} {r['ir']:+7.4f} {r['win']:5.1f}%  {r['desc']}")

# ═══ BACKTEST ═══
print("\n" + "="*70)
print("分组回测")
print("="*70)

def bt(panel, sig, ret='correct_fwd_ret_5', pct=0.20):
    dates = sorted(panel['trade_date'].unique())
    rets = []
    for d in dates:
        sub = panel[panel['trade_date']==d].dropna(subset=[sig, ret])
        if len(sub) < 30: continue
        n = max(3, int(len(sub)*pct))
        sub = sub.sort_values(sig, ascending=False)
        rets.append(np.mean(sub.iloc[:n][ret].values)/100.0)
    a = np.array(rets)
    if len(a) < 5: return {}
    ann = a.mean()*252*100
    vol = a.std(ddof=1)*np.sqrt(252)*100
    sr = a.mean()/(a.std(ddof=1)+1e-10)*np.sqrt(252)
    wr = (a>0).mean()*100
    cum = pd.Series(1+a).cumprod().values
    peak = np.maximum.accumulate(cum)
    mdd = (cum/peak-1).min()*100
    return {'ann':round(ann,2),'vol':round(vol,2),'sr':round(sr,3),'win':round(wr,1),'mdd':round(mdd,2),
            'calmar':round(ann/100/(abs(mdd)/100+1e-10),3),'n':len(a)}

print("\n── Top 30 因子 (Long-Only, 未来5日, Top20%, 无成本) ──")
print(f"{'因子':25s} {'年化%':8s} {'波动%':8s} {'Sharpe':8s} {'胜率%':5s} {'回撤%':8s} {'卡玛':8s}  说明")
print("-"*105)
all_bt = []
for cfg in configs:
    r = bt(panel_ext, cfg['n'])
    if r: all_bt.append({'factor':cfg['n'],**r,'desc':cfg['d']})
all_bt.sort(key=lambda x: x['sr'], reverse=True)

for r in all_bt[:30]:
    print(f"{r['factor']:25s} {r['ann']:7.2f}% {r['vol']:7.2f}% {r['sr']:+7.3f} {r['win']:5.1f}% {r['mdd']:7.2f}% {r['calmar']:+7.3f}  {r['desc']}")

# ═══ COMPARISON: weighting vs simple ═══
print("\n" + "="*70)
print("核心对比分析")
print("="*70)

print("\n① 近期 vs 远期收益有效性 (各周期反转因子的IC)")
print(f"{'窗口':8s} {'rev_IC':10s} {'rev_IR':10s} {'mom_IC':10s} {'mom_IR':10s}")
print("-"*50)
for w in ['1d','3d','5d','10d','20d','60d']:
    r_rev = ic(panel_ext, f'rev_{w}')
    r_mom = ic(panel_ext, f'mom_{w}')
    print(f"{w:8s} {r_rev.get('ic',0):+9.5f} {r_rev.get('ir',0):+9.4f} {r_mom.get('ic',0):+9.5f} {r_mom.get('ir',0):+9.4f}")

print("\n② 加权 vs 简单动量/反转")
print(f"{'窗口':10s} {'Simple':12s} {'ExpWeighted':12s} {'LinWeighted':12s}")
print("-"*50)
for mode, factor_prefix in [('动量','mom'),('反转','rev')]:
    print(f"\n  {mode}:")
    for w in ['3d','5d','10d','20d']:
        r_s = ic(panel_ext, f'{factor_prefix}_{w}')
        r_e = ic(panel_ext, f'{factor_prefix}_exp_{w}')
        r_l = ic(panel_ext, f'{factor_prefix}_lin_{w}')
        print(f"  {w:8s} IC={r_s.get('ic',0):+.5f}/IR={r_s.get('ir',0):+.4f}  IC={r_e.get('ic',0):+.5f}/IR={r_e.get('ir',0):+.4f}  IC={r_l.get('ic',0):+.5f}/IR={r_l.get('ir',0):+.4f}")

print("\n③ 高波×高收 因子表现")
print(f"{'因子':30s} {'IC':10s} {'IR':8s} {'年化%':8s} {'Sharpe':8s} {'回撤%':8s}")
print("-"*80)
for wr,wv in [('3d','5d'),('5d','10d'),('10d','20d')]:
    fn = f'r_retXvol_{wr}_{wv}'
    r_ic = ic(panel_ext, fn)
    r_bt = bt(panel_ext, fn)
    if r_bt:
        print(f"{fn:30s} {r_ic.get('ic',0):+.5f} {r_ic.get('ir',0):+.4f} {r_bt['ann']:7.2f}% {r_bt['sr']:+7.3f} {r_bt['mdd']:7.2f}%")

print("\n④ 各因子类别最佳表现:")
categories = [
    ('动量', [f'mom_{w}' for w in ['1d','3d','5d','10d','20d']]),
    ('反转', [f'rev_{w}' for w in ['1d','3d','5d','10d','20d']]),
    ('加权动量', [f'mom_exp_{w}' for w in ['3d','5d']]+[f'mom_lin_{w}' for w in ['3d','5d']]),
    ('加权反转', [f'rev_exp_{w}' for w in ['3d','5d']]+[f'rev_lin_{w}' for w in ['3d','5d']]),
    ('波动率', [f'r_vol_{w}' for w in ['5d','10d','20d']]),
    ('加速', [f'r_accel_{l}' for l in ['3d_1d','5d_20d','3d_20d']]),
    ('★高波高收', [f'r_retXvol_{wr}_{wv}' for wr,wv in [('3d','5d'),('5d','10d'),('10d','20d')]]),
    ('风险调整动量', [f'risk_mom_{wr}_{wv}' for wr,wv in [('3d','5d'),('5d','10d'),('10d','20d')]]),
    ('上涨占比', [f'r_pos_pct_{w}' for w in ['5d','10d','20d']]),
]
print(f"{'类别':18s} {'最佳因子':22s} {'IC':10s} {'IR':8s} {'年化%':8s} {'Sharpe':8s}")
print("-"*85)
for cat, factors in categories:
    valid = [f for f in factors if f in panel_ext.columns]
    best = max(valid, key=lambda f: bt(panel_ext,f).get('sr',-999)) if valid else None
    if best:
        ri = ic(panel_ext, best)
        rb = bt(panel_ext, best)
        print(f"{cat:18s} {best:22s} {ri.get('ic',0):+.5f} {ri.get('ir',0):+.4f} {rb['ann']:7.2f}% {rb['sr']:+7.3f}")

# ═══ WINNERS SUMMARY ═══
print("\n" + "="*70)
print("总结：最佳因子与经济学含义")
print("="*70)

# Best overall factor
best_overall = all_bt[0]
print(f"\n综合最佳因子: {best_overall['factor']}")
print(f"  IC={next((r['ic'] for r in results_1d+results_5d if r['factor']==best_overall['factor']),'?')}, SR={best_overall['sr']}, 年化={best_overall['ann']}%, 回撤={best_overall['mdd']}%")
print(f"  含义: {cfg_map[best_overall['factor']]['d']}")

# Best from each approach
print(f"\n各类别最佳建议因子:")
for cat, factors in categories:
    valid = [f for f in factors if f in panel_ext.columns]
    best = max(valid, key=lambda f: bt(panel_ext,f).get('sr',-999)) if valid else None
    if best:
        ri = ic(panel_ext, best)
        rb = bt(panel_ext, best)
        print(f"  {cat:18s} → {best:22s} IC={ri.get('ic',0):+.5f} SR={rb['sr']:.3f} Ann={rb['ann']:.1f}%")

# ═══ SAVE RESULTS ═══
print("\n保存结果...")
pd.DataFrame(results_1d).to_csv(os.path.join(OUT,'ic_1d.csv'), index=False)
pd.DataFrame(results_5d).to_csv(os.path.join(OUT,'ic_5d.csv'), index=False)
pd.DataFrame(all_bt).to_csv(os.path.join(OUT,'backtest.csv'), index=False)

# Save best factor names
best_names = {cat: max([f for f in factors if f in panel_ext.columns], 
                       key=lambda f: bt(panel_ext,f).get('sr',-999), default='') 
              for cat, factors in categories}
with open(os.path.join(OUT, 'best_factors.json'), 'w') as f:
    json.dump(best_names, f, ensure_ascii=False, indent=2)

print(f"全部结果已保存到 {OUT}")
print("完成!")
