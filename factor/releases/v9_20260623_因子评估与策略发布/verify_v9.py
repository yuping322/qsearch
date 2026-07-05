#!/usr/bin/env python3
import os, json, sys
BASE = os.path.dirname(os.path.abspath(__file__))
errors = []
def check(cond, msg, emoji="✅"):
    if cond: print(f"  {emoji} {msg}")
    else: errors.append(msg) and print(f"  ❌ {msg}")
print("=== v9 发布包验证 ===")
check(os.path.isdir(BASE+"/daily_data"),"daily_data/")
check(os.path.isdir(BASE+"/factors"),"factors/")
check(os.path.isdir(BASE+"/strategies"),"strategies/")
check(os.path.isfile(BASE+"/factor_ranking.csv"),"factor_ranking.csv")
check(os.path.isfile(BASE+"/comprehensive_analysis.json"),"comprehensive_analysis.json")
check(os.path.isfile(BASE+"/best_strategy.json"),"best_strategy.json")
with open(BASE+"/best_strategy.json") as f: s=json.load(f)
check("factors" in s,"best_strategy has factors")
p=BASE+"/daily_data/FACTOR_SIGNALS_CSI500.parquet"
if os.path.isfile(p):
    sz=os.path.getsize(p)/1024/1024
    check(sz>10,f"parquet={sz:.0f}MB",emoji="📦")
if errors: print(f"\n⚠️  {len(errors)} problems"); sys.exit(1)
else: print("\n✅ v9 发布包完整可用!")
