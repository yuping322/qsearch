#!/usr/bin/env python3
"""
验证脚本 — 检查v5发布版本的文件完整性 + 策略配置完整性

用法:
    python3 verify/verify_v5.py

返回:
    OK: 所有检查通过
    FAIL: 发现缺失/异常
"""

import os
import json
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def check(condition, msg):
    if condition:
        print(f"  ✅ {msg}")
        return True
    else:
        print(f"  ❌ {msg}")
        return False

def main():
    print(f"\n=== v5 发布版本完整性验证 ===")
    print(f"BASE: {BASE}\n")
    
    errors = []
    
    # 1. 核心文件检查
    print("\n📁 目录结构:")
    required_dirs = ["factors", "daily_data", "analysis", "verify"]
    for d in required_dirs:
        p = os.path.join(BASE, d)
        errors.append(not os.path.isdir(p))
        check(os.path.isdir(p), f"{d}/")
    
    # 2. 必须文件
    print("\n📄 必须文件:")
    required_files = [
        "README.md",
        "strategy.json",
        "factors/factor_families.json",
        "factors/top_factors.json",
        "analysis/FACTOR_ANALYSIS_v5.md",
        "daily_data/FACTOR_SIGNALS_CSI500.parquet",
        "daily_data/FACTOR_DAILY_RAW.csv",
        "daily_data/README.md",
        "verify/verify_v5.py",
    ]
    for f in required_files:
        p = os.path.join(BASE, f)
        exists = os.path.isfile(p)
        if not exists:
            errors.append(True)
        check(exists, f)
    
    # 3. 策略配置检查
    print("\n📊 策略配置:")
    strategy_path = os.path.join(BASE, "strategy.json")
    if os.path.isfile(strategy_path):
        with open(strategy_path) as f:
            strategy = json.load(f)
        
        required_keys = ["strategies", "available_factors_46"]
        for k in required_keys:
            errors.append(k not in strategy)
            check(k in strategy, f"strategy.json 含 {k}")
        
        if "strategies" in strategy:
            print(f"  策略层: {list(strategy['strategies'].keys())}")
            for name, conf in strategy["strategies"].items():
                factors = conf.get("factors", {})
                total_w = sum(factors.values())
                print(f"    {name}: {len(factors)}因子 权重和={total_w:.2f}")
                if abs(total_w - 1.0) > 0.01:
                    errors.append(True)
                    print(f"    ⚠️ 权重和不等于1.0")
    
    # 4. 因子族检查
    print("\n📚 因子族:")
    families_path = os.path.join(BASE, "factors/factor_families.json")
    if os.path.isfile(families_path):
        with open(families_path) as f:
            families = json.load(f)
        ff = families.get("factor_families", {})
        print(f"  因子族数: {len(ff)}")
        total_factors = sum(v.get("count", 0) for v in ff.values())
        print(f"  总因子数(含重复): {total_factors}")
    
    # 5. Parquet检查(仅文件大小)
    print("\n💾 数据文件:")
    parquet_path = os.path.join(BASE, "daily_data/FACTOR_SIGNALS_CSI500.parquet")
    if os.path.isfile(parquet_path):
        size_mb = os.path.getsize(parquet_path) / 1024 / 1024
        check(size_mb > 10, f"parquet大小: {size_mb:.1f}MB (>10MB)")
    
    raw_path = os.path.join(BASE, "daily_data/FACTOR_DAILY_RAW.csv")
    if os.path.isfile(raw_path):
        size_mb = os.path.getsize(raw_path) / 1024 / 1024
        check(size_mb > 0.5, f"RAW.csv大小: {size_mb:.2f}MB (>0.5MB)")
    
    # 结果
    print("\n" + "=" * 50)
    if any(errors):
        print(f"⚠️  发现 {sum(errors)} 个问题, 请检查")
        sys.exit(1)
    else:
        print("✅ 所有检查通过, v5发布包完整可用!")
        print(f"📦 位置: {BASE}")
        sys.exit(0)

if __name__ == "__main__":
    main()
