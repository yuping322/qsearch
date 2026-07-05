#!/usr/bin/env python3
"""
防重复发布检查脚本 — 在创建新发布前运行

用法:
  python3 _check_duplicate.py 策略名
  python3 _check_duplicate.py M6_积极Alpha

返回:
  - 若无重复: exit code 0, 打印 "OK"
  - 若已存在: exit code 1, 打印冲突详情
"""

import json
import sys
import os
import hashlib

RELEASES_DIR = os.path.dirname(os.path.abspath(__file__))

def get_released_strategies():
    """扫描 releases 目录，返回所有已发布的策略名和签名"""
    released = []
    for item in os.listdir(RELEASES_DIR):
        strategy_json = os.path.join(RELEASES_DIR, item, 'strategy.json')
        if os.path.isfile(strategy_json):
            with open(strategy_json) as f:
                data = json.load(f)
            # 策略签名：因子id+权重排序后的hash
            factors = sorted(
                [f'{f["id"]}:{f.get("weight", 0)}' for f in data.get('factors', [])]
            )
            signature = hashlib.md5('|'.join(factors).encode()).hexdigest()
            released.append({
                'dir': item,
                'name': data.get('strategy_name', ''),
                'signature': signature,
                'factors': factors,
                'date': data.get('release_date', '')
            })
    return released

def main():
    if len(sys.argv) < 2:
        print("用法: python3 _check_duplicate.py <策略名>")
        print("       python3 _check_duplicate.py <策略配置JSON文件路径>")
        sys.exit(1)

    arg = sys.argv[1]
    
    # 如果传的是 JSON 文件路径，从文件读取
    if os.path.isfile(arg):
        with open(arg) as f:
            new_data = json.load(f)
    else:
        # 否则尝试当作策略名匹配
        new_name = arg
        new_signature = None
        released = get_released_strategies()
        
        # 检查同名
        for r in released:
            if r['name'] == new_name:
                print(f"❌ 重复发布: 策略名 '{new_name}' 已存在于 {r['dir']} (发布于 {r['date']})")
                sys.exit(1)
        
        print(f"✅ 无同名策略冲突: '{new_name}'")
        sys.exit(0)
    
    # 基于 JSON 配置检查
    new_name = new_data.get('strategy_name', 'unknown')
    new_factors = sorted(
        [f'{f["id"]}:{f.get("weight", 0)}' for f in new_data.get('factors', [])]
    )
    new_signature = hashlib.md5('|'.join(new_factors).encode()).hexdigest()
    
    released = get_released_strategies()
    
    # 检查同名
    for r in released:
        if r['name'] == new_name:
            print(f"❌ 同名冲突: '{new_name}' 已发布于 {r['dir']} ({r['date']})")
            sys.exit(1)
    
    # 检查同因子签名
    for r in released:
        if r['signature'] == new_signature:
            print(f"❌ 相同因子组合: '{new_name}' 与 {r['dir']} 的因子+权重完全一致")
            print(f"   已存在因子: {r['factors']}")
            sys.exit(1)
    
    print(f"✅ 无重复: '{new_name}' 可以发布")
    print(f"   因子签名: {new_signature}")
    print(f"   因子: {new_factors}")
    sys.exit(0)

if __name__ == '__main__':
    main()
