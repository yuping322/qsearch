#!/usr/bin/env python3
"""验证 v8 发布包完整性"""
import os, json, sys
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
errors = []
def check(cond, msg):
    if cond: print(f"  ✅ {msg}")
    else:
        print(f"  ❌ {msg}")
        errors.append(msg)
print("=== v8 发布包验证 ===")
check(os.path.isdir(BASE + '/daily_data'), 'daily_data/')
check(os.path.isdir(BASE + '/factors'), 'factors/')
check(os.path.isfile(BASE + '/strategy.json'), 'strategy.json')
check(os.path.isfile(BASE + '/factor_ranking.csv'), 'factor_ranking.csv')
check(os.path.isfile(BASE + '/comprehensive_analysis.json'), 'comprehensive_analysis.json')
# strategy.json
with open(BASE + '/strategy.json') as f:
    s = json.load(f)
check('strategies' in s, 'strategy.json has strategies')
check(len(s.get('strategies',[])) > 0, f"Has {len(s.get('strategies',[]))} strategies")
# parquet
parquet_path = BASE + '/daily_data/FACTOR_SIGNALS_CSI500.parquet'
if os.path.isfile(parquet_path):
    sz_mb = os.path.getsize(parquet_path) / 1024 / 1024
    check(sz_mb > 10, f"parquet={sz_mb:.1f}MB")
print()
if errors:
    print(f"⚠️  {len(errors)} problems found")
    sys.exit(1)
else:
    print("✅ v8 发布包完整可用!")
    sys.exit(0)
