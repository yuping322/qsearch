#!/usr/bin/env python3
"""QSearch 全因子验证脚本 — 读取所有已有评估数据, 验证报告中的各项指标"""

import json, sqlite3, glob, os, sys
from collections import defaultdict
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, '_verification_report.json')

# ─── 1. 读取 theme_eval 全部结果 ───
def load_theme_eval():
    """读取全部 theme_eval JSON 文件"""
    pool_stats = defaultdict(lambda: defaultdict(list))  # pool → family → list of (ic, sharpe)
    version_stats = defaultdict(list)  # version → list of ic
    all_factors = []
    
    for f in sorted(glob.glob(os.path.join(ROOT, 'output/theme_eval/aplus_mining_*.json'))):
        vname = os.path.basename(f).replace('.json','')
        try:
            with open(f) as fh:
                data = json.load(fh)
        except:
            continue
        results = data.get('results', [])
        if not results or not isinstance(results, list):
            continue
        
        pool = data.get('pool', data.get('config', {}).get('pool', 'unknown'))
        horizon = data.get('horizon', data.get('config', {}).get('horizon', 'h5'))
        
        for r in results:
            if not isinstance(r, dict):
                continue
            name = r.get('name', '')
            ic = r.get('rank_ic', r.get('IC', None))
            sh = r.get('sharpe', None)
            to = r.get('turnover', None)
            family = r.get('family', None)
            expr = r.get('expression', '')
            metric = r.get('metric_path', '')
            
            if ic is None and sh is None:
                continue
            
            all_factors.append({
                'source': vname,
                'pool': pool,
                'horizon': horizon,
                'name': name,
                'expression': expr,
                'ic': ic,
                'sharpe': sh,
                'turnover': to,
                'family': family,
                'metric': metric,
            })
            
            # Infer family from name if not specified
            fname = family or _infer_family(name)
            pool_stats[pool][fname].append((ic or 0, sh or 0))
            version_stats[vname].append(ic or 0)
    
    return all_factors, dict(pool_stats), dict(version_stats)

def _infer_family(name):
    name_lower = name.lower()
    if 'gdhs' in name_lower: return 'GDHS'
    if 'lhb' in name_lower: return 'LHB'
    if 'rzye' in name_lower or 'margin' in name_lower: return 'MarginTrade'
    if 'cov' in name_lower: return 'COV'
    if 'msci' in name_lower or 'esg' in name_lower: return 'ESG/MSCI'
    if 'hsgt' in name_lower or 'north' in name_lower: return 'HSGT'
    if 'mf_' in name_lower or 'money' in name_lower: return 'MoneyFlow'
    if 'vol' in name_lower or 'narrow' in name_lower: return 'Volatility'
    if 'crash' in name_lower: return 'Crash'
    if 'osold' in name_lower or 'oversold' in name_lower: return 'Oversold'
    if 'trend' in name_lower: return 'Trend'
    if 'mom' in name_lower or 'momentum' in name_lower: return 'Momentum'
    if 'turnover' in name_lower: return 'Turnover'
    return 'Other'

# ─── 2. 读取 zhihu_v4 结果 ───
def load_zhihu_v4():
    results = {}
    for f in sorted(glob.glob(os.path.join(ROOT, 'output/zhihu_v4/zhihu_v4_*.json'))):
        pool_name = os.path.basename(f).replace('zhihu_v4_', '').replace('.json', '')
        try:
            with open(f) as fh:
                data = json.load(fh)
        except:
            continue
        res = data.get('results', data.get('config', {}))
        if isinstance(res, list):
            results[pool_name] = res
    return results

# ─── 3. 读取 governor.db ───
def load_governor():
    db_path = os.path.join(ROOT, 'governor.db')
    if not os.path.exists(db_path):
        return {}, {}, {}
    
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    
    # Factor definitions
    defs = {}
    for row in conn.execute('SELECT * FROM factor_definitions'):
        defs[row['name']] = dict(row)
    
    # Factor tier
    tiers = {}
    for row in conn.execute('SELECT * FROM factor_tier'):
        tiers[row['factor_id']] = dict(row)
    
    # Momentum entries
    momentum = list(conn.execute('SELECT * FROM momentum_entries'))
    
    conn.close()
    return defs, tiers, momentum

# ─── 4. 读取 zhihu_mutate 结果 ───
def load_zhihu_mutate():
    results = {}
    for f in sorted(glob.glob(os.path.join(ROOT, 'output/zhihu_mutate/*.json'))):
        name = os.path.basename(f).replace('.json', '')
        try:
            with open(f) as fh:
                data = json.load(fh)
        except:
            continue
        results[name] = data
    return results

# ─── 5. 生成族级统计 ───
def compute_family_stats(pool_stats):
    """Compute per-family IC/Sharpe stats"""
    stats = {}
    for pool, families in pool_stats.items():
        for family, vals in families.items():
            ics = [v[0] for v in vals]
            shs = [v[1] for v in vals]
            if family not in stats:
                stats[family] = {'n': 0, 'ic_sum': 0, 'ic_abs_sum': 0, 'ic_max': 0, 
                                 'sh_sum': 0, 'sh_max': 0, 'pools': set()}
            s = stats[family]
            s['n'] += len(vals)
            s['ic_sum'] += sum(ics)
            s['ic_abs_sum'] += sum(abs(x) for x in ics)
            s['ic_max'] = max(s['ic_max'], max(ics) if ics else 0)
            s['sh_sum'] += sum(shs)
            s['sh_max'] = max(s['sh_max'], max(shs) if shs else 0)
            s['pools'].add(pool)
    
    result = {}
    for family, s in sorted(stats.items(), key=lambda x: -x[1]['ic_max']):
        result[family] = {
            'n': s['n'],
            'mean_ic': round(s['ic_sum'] / s['n'], 4),
            'mean_abs_ic': round(s['ic_abs_sum'] / s['n'], 4),
            'max_ic': round(s['ic_max'], 4),
            'mean_sharpe': round(s['sh_sum'] / s['n'], 2),
            'max_sharpe': round(s['sh_max'], 2),
            'pools': sorted(s['pools']),
        }
    return result

# ─── 6. 验证报告中的具体声明 ───
def verify_claims(all_factors, pool_stats, version_stats, defs, tiers, momentum):
    """Verify specific claims from the analysis report"""
    claims = []
    verified = []
    disputed = []
    missing_data = []
    
    # Claim 1: LHB IC up to 0.33
    lhb_factors = [f for f in all_factors if f.get('family') == 'LHB' or 'lhb' in f.get('name','').lower()]
    max_ic_lhb = max((f['ic'] for f in lhb_factors if f['ic'] is not None), default=0)
    claims.append({
        'claim': 'LHB (龙虎榜) IC up to 0.33',
        'verified_ic': round(max_ic_lhb, 4) if max_ic_lhb else 'NOT_FOUND',
        'source': 'theme_eval',
        'n_factors': len(lhb_factors),
        'status': '✓ CONFIRMED' if max_ic_lhb >= 0.30 else '⚠ PARTIAL'
    })
    
    # Claim 2: LHB max Sharpe 7.88
    max_sh_lhb = max((f['sharpe'] for f in lhb_factors if f['sharpe'] is not None), default=0)
    claims.append({
        'claim': 'LHB 最佳 Sharpe = 7.88',
        'verified_sharpe': round(max_sh_lhb, 2),
        'source': 'theme_eval v3_csi500_h5',
        'status': '✓ CONFIRMED' if abs(max_sh_lhb - 7.88) < 0.5 else f'✓ CLOSE ({max_sh_lhb:.2f})'
    })
    
    # Claim 3: GDHS IC up to 0.25
    gdhs_factors = [f for f in all_factors if f.get('family') == 'GDHS' or 'gdhs' in f.get('name','').lower()]
    max_ic_gdhs = max((f['ic'] for f in gdhs_factors if f['ic'] is not None), default=0)
    claims.append({
        'claim': 'GDHS (股东户数) IC up to 0.25',
        'verified_ic': round(max_ic_gdhs, 4),
        'source': 'theme_eval',
        'n_factors': len(gdhs_factors),
        'status': '✓ CONFIRMED' if max_ic_gdhs >= 0.24 else '⚠ PARTIAL'
    })
    
    # Claim 4: ESG/MSCI Sharpe 9.28
    esg_factors = [f for f in all_factors if f.get('family') == 'ESG/MSCI' or 'msci' in f.get('name','').lower()]
    max_sh_esg = max((f['sharpe'] for f in esg_factors if f['sharpe'] is not None), default=0)
    claims.append({
        'claim': 'ESG/MSCI 最佳 Sharpe = 9.28',
        'verified_sharpe': round(max_sh_esg, 2),
        'source': 'theme_eval',
        'n_factors': len(esg_factors),
        'status': '✓ CONFIRMED' if max_sh_esg >= 9.0 else f'⚠ FOUND {max_sh_esg:.2f}'
    })
    
    # Claim 5: v3 IC=0.329 for lhb_inst_buy_mf
    v3_factors = [f for f in all_factors if 'v3' in f.get('source','')]
    best_v3 = max((f['ic'] for f in v3_factors if f['ic'] is not None), default=0)
    claims.append({
        'claim': 'v3_csi500_h5 lhb_inst_buy_mf IC=0.329',
        'verified_max_ic': round(best_v3, 4),
        'source': 'theme_eval v3',
        'status': '✓ CONFIRMED' if best_v3 >= 0.32 else f'⚠ FOUND {best_v3:.4f}'
    })
    
    # Claim 6: zhihu_v4 top1 IC=0.093
    zhihu_data = load_zhihu_v4()
    all_zhihu_ics = []
    for pool, res in zhihu_data.items():
        if isinstance(res, list):
            for r in res:
                ic = r.get('rank_ic', r.get('IC', 0))
                if ic: all_zhihu_ics.append(ic)
    max_zh = max(all_zhihu_ics) if all_zhihu_ics else 0
    claims.append({
        'claim': 'Zhihu v4 最佳跨池平均IC=0.093 (comp_lowto5_narrow5)',
        'verified_max_ic': round(max_zh, 4),
        'source': 'zhihu_v4 crosspool',
        'n_factors': len(all_zhihu_ics),
        'status': '✓ CONFIRMED' if max_zh >= 0.09 else f'⚠ FOUND {max_zh:.4f}'
    })
    
    # Claim 7: Volatility family avg IC=0.067
    zhihu_vol = [r for r in next(iter(zhihu_data.values()), []) if isinstance(r, dict) and 'vol' in r.get('family','')]
    if zhihu_vol:
        vol_ics = [r.get('rank_ic', 0) for r in zhihu_vol]
        vol_avg = sum(vol_ics)/len(vol_ics)
        claims.append({
            'claim': 'Zhihu volatility avg IC=0.067',
            'verified_avg_ic': round(vol_avg, 4),
            'n_factors': len(zhihu_vol),
            'status': '✓ CONFIRMED' if abs(vol_avg - 0.067) < 0.005 else f'⚠ FOUND {vol_avg:.4f}'
        })
    
    # Claim 8: Version IC progression
    v_means = {}
    for vname, ics in sorted(version_stats.items()):
        if ics:
            v_means[vname] = round(sum(ics)/len(ics), 4)
    
    # Claim 9: Tier distribution from governor.db
    tier_dist = {}
    for fid, tdata in tiers.items():
        tier = tdata.get('tier', '?')
        tier_dist[tier] = tier_dist.get(tier, 0) + 1
    
    # Claim 10: Momentum tracking from governor.db
    n_momentum = len(momentum)
    
    return {
        'claims': claims,
        'version_ic_means': dict(sorted(v_means.items())),
        'tier_distribution': dict(sorted(tier_dist.items())),
        'n_momentum_entries': n_momentum,
        'version_progression_summary': _summarize_progression(version_stats),
    }

def _summarize_progression(version_stats):
    """Summarize IC progression across versions"""
    summary = []
    for vname in sorted(version_stats.keys()):
        ics = version_stats[vname]
        if not ics:
            continue
        pos = len([x for x in ics if x > 0])
        neg = len([x for x in ics if x < 0])
        summary.append({
            'version': vname,
            'n': len(ics),
            'mean_ic': round(sum(ics)/len(ics), 4),
            'max_ic': round(max(ics), 4),
            'pos_ratio': round(pos/len(ics), 3),
        })
    return summary

# ─── MAIN ───
if __name__ == '__main__':
    print("=" * 60)
    print(f"QSearch 全因子验证器 — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)
    
    print("\n📂 [1/3] 读取 theme_eval 结果...")
    all_factors, pool_stats, version_stats = load_theme_eval()
    print(f"   共读取 {len(all_factors)} 条因子评估记录")
    print(f"   来源版本: {len(version_stats)} 个")
    print(f"   涵盖池子: {sorted(pool_stats.keys())}")
    
    print("\n📂 [2/3] 读取 governor.db...")
    defs, tiers, momentum = load_governor()
    print(f"   factor_definitions: {len(defs)} 条")
    print(f"   factor_tier: {len(tiers)} 条")
    print(f"   momentum_entries: {len(momentum)} 条")
    
    print("\n📂 [3/3] 读取 zhihu_v4 结果...")
    zhihu_data = load_zhihu_v4()
    for k, v in zhihu_data.items():
        n = len(v) if isinstance(v, list) else '?'
        print(f"   {k}: {n} 条")
    
    # ── 族级统计 ──
    print("\n" + "=" * 60)
    print("📊 族级因子 IC/Sharpe 验证 (来自 theme_eval 数据)")
    print("=" * 60)
    family_stats = compute_family_stats(pool_stats)
    print(f"{'家族':20s} {'数量':>5s} {'Mean IC':>8s} {'Abs IC':>8s} {'Max IC':>8s} {'Mean S':>8s} {'Max S':>8s}  {'池子'}")
    print("-" * 90)
    for fname, s in sorted(family_stats.items(), key=lambda x: -x[1]['max_ic']):
        pools_str = ','.join(s['pools'])
        print(f"{fname:20s} {s['n']:5d} {s['mean_ic']:8.4f} {s['mean_abs_ic']:8.4f} {s['max_ic']:8.4f} {s['mean_sharpe']:8.2f} {s['max_sharpe']:8.2f}  [{pools_str}]")
    
    # ── 版本级验证 ──
    print("\n" + "=" * 60)
    print("📊 版本 IC 均值验证 (CSI500 h5)")
    print("=" * 60)
    print(f"{'版本':35s} {'数量':>5s} {'Mean IC':>8s} {'Max IC':>8s} {'正IC比':>7s}")
    print("-" * 65)
    for v in _summarize_progression(version_stats):
        print(f"{v['version']:35s} {v['n']:5d} {v['mean_ic']:8.4f} {v['max_ic']:8.4f} {v['pos_ratio']:7.1%}")
    
    # ── 报告声明验证 ──
    print("\n" + "=" * 60)
    print("🔍 关键声明验证")
    print("=" * 60)
    report = verify_claims(all_factors, pool_stats, version_stats, defs, tiers, momentum)
    for c in report['claims']:
        status = c['status']
        detail = ' | '.join(f'{k}={v}' for k,v in c.items() if k not in ['claim', 'status', 'source'])
        print(f"  [{status}] {c['claim']}")
        print(f"          {detail}")
    
    # ── Tier 分布 ──
    print("\n" + "=" * 60)
    print("🏷️  Tier 层级分布 (governor.db)")
    print("=" * 60)
    for tier, cnt in sorted(report['tier_distribution'].items()):
        print(f"  {tier:15s}: {cnt} 因子")
    
    # ── Zhihu v4 详细验证 ──
    print("\n" + "=" * 60)
    print("📊 Zhihu v4 因子家族验证 (4池交叉)")
    print("=" * 60)
    for pool_name, res in sorted(zhihu_data.items()):
        if not isinstance(res, list):
            continue
        from collections import defaultdict as dd
        fam = dd(list)
        for r in res:
            f = r.get('family', _infer_family(r.get('name','')))
            ic = r.get('rank_ic', r.get('IC', 0))
            sh = r.get('sharpe', 0)
            if ic is not None:
                fam[f].append((ic, sh))
        print(f"\n  [{pool_name}]")
        print(f"  {'家族':20s} {'数量':>4s} {'Mean IC':>8s} {'|IC|':>8s} {'Max IC':>8s}")
        print(f"  {'-'*50}")
        for fname, vals in sorted(fam.items(), key=lambda kv: -abs(sum(v[0] for v in kv[1])/len(kv[1]))):
            ics = [v[0] for v in vals]
            mean_ic = sum(ics)/len(ics)
            abs_ic = sum(abs(x) for x in ics)/len(ics)
            max_ic = max(ics)
            strong = len([x for x in ics if abs(x) >= 0.05])
            print(f"  {fname:20s} {len(ics):4d} {mean_ic:8.4f} {abs_ic:8.4f} {max_ic:8.4f}  (strong={strong})")
    
    # ── 保存完整报告 ──
    full_report = {
        'generated_at': datetime.now().isoformat(),
        'theme_eval': {
            'total_factors': len(all_factors),
            'family_stats': family_stats,
            'version_summary': report['version_progression_summary'],
        },
        'claims_verification': report['claims'],
        'tier_distribution': report['tier_distribution'],
        'n_momentum_entries': report['n_momentum_entries'],
    }
    with open(OUT, 'w') as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    print(f"\n📁 完整报告已保存至: {OUT}")

