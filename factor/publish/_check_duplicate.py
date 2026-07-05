#!/usr/bin/env python3
"""
防重复发布检查脚本 — 在创建新发布前运行

用法:
  python3 _check_duplicate.py                     # 列出已发布策略
  python3 _check_duplicate.py strategy.json       # 检查新策略是否有重复
"""

import json, sys, hashlib
from pathlib import Path

PUBLISH_DIR = Path(__file__).resolve().parent

def get_released():
    """扫描 publish 目录，返回所有已发布的策略名和签名"""
    released = []
    for item in sorted(PUBLISH_DIR.iterdir()):
        if not item.is_dir() or item.is_symlink() or item.name.startswith('.'):
            continue
        sj = item / 'strategy.json'
        if not sj.is_file():
            continue
        with open(sj) as f:
            data = json.load(f)
        strategies = data.get('strategies', {})
        for sid, strat in strategies.items():
            fw = strat.get('factors', {})
            factors = sorted([f'{k}:{v}' for k, v in fw.items()])
            sig = hashlib.md5('|'.join(factors).encode()).hexdigest()
            released.append({
                'dir': item.name,
                'strategy_id': sid,
                'name': strat.get('name', sid),
                'signature': sig,
                'factors': factors,
                'date': data.get('release_date', '')
            })
    return released

def main():
    released = get_released()

    if len(sys.argv) < 2:
        print(f"已发布 {len(released)} 个策略:\n")
        for r in released:
            print(f"  {r['dir']:45s} {r['name']:30s} [{r['date']}]")
        print("\n用法: python3 _check_duplicate.py <新策略JSON路径>")
        return

    with open(sys.argv[1]) as f:
        new_data = json.load(f)
    new_strategies = new_data.get('strategies', {})
    if not new_strategies:
        print("JSON 中没有找到 strategies 字段")
        return

    has_conflict = False
    for sid, strat in new_strategies.items():
        new_name = strat.get('name', sid)
        new_factors = sorted([f'{k}:{v}' for k, v in strat.get('factors', {}).items()])
        new_sig = hashlib.md5('|'.join(new_factors).encode()).hexdigest()

        for r in released:
            if r['name'] == new_name:
                print(f"❌ 同名冲突: '{new_name}' 已存在于 {r['dir']} ({r['date']})")
                has_conflict = True
            if r['signature'] == new_sig:
                print(f"❌ 相同因子组合: '{new_name}' 与 {r['dir']}/{r['strategy_id']} 的因子+权重完全一致")
                has_conflict = True

    if has_conflict:
        sys.exit(1)
    print("✅ 所有策略无重复, 可以发布")

if __name__ == '__main__':
    main()
