"""
一键生成/更新所有股票池文件。

将概念池、行业池、指数池的成分股列表写入 `data/universe/{name}_{YYYY-MM}.txt`。

用法:
    python -m qsearch.cli.universes                    # 一键生成全部
    python -m qsearch.cli.universes --type concept      # 仅概念池
    python -m qsearch.cli.universes --type industry     # 仅行业池
    python -m qsearch.cli.universes --type index        # 仅指数池
    python -m qsearch.cli.universes --date 2026-06      # 指定日期
"""

import argparse
import glob
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
UNIVERSE_DIR = ROOT / "data" / "universe"
CONCEPT_DIR = ROOT / "data" / "concept"
INDUSTRY_DIR = ROOT / "data" / "industry"


def _resolve_date(date_str: str | None) -> str:
    if date_str:
        return date_str
    import datetime
    today = datetime.date.today()
    return f"{today.year}-{today.month:02d}"


def _write_codes(name: str, codes: list[str], date: str):
    UNIVERSE_DIR.mkdir(parents=True, exist_ok=True)
    path = UNIVERSE_DIR / f"{name}_{date}.txt"
    path.write_text("\n".join(codes))
    print(f"  ✅ {path.name}  ({len(codes)} 只)")


def generate_concept(date: str):
    print(f"\n{'='*60}")
    print(f"  概念池生成 ({date})")
    print(f"{'='*60}")
    count = 0
    for f in sorted(CONCEPT_DIR.glob("concept_*.txt")):
        name = f.stem  # concept_半导体
        codes = [line.strip() for line in f.read_text().strip().split("\n") if line.strip()]
        if not codes:
            continue
        _write_codes(name, codes, date)
        count += 1
    print(f"  共 {count} 个概念池")


def generate_industry(date: str):
    print(f"\n{'='*60}")
    print(f"  行业池生成 ({date})")
    print(f"{'='*60}")
    parquets = sorted(INDUSTRY_DIR.glob("industry_*.parquet"))
    if not parquets:
        print("  未找到 industry_*.parquet，跳过")
        return
    df = pd.read_parquet(parquets[-1])
    count = 0
    for industry, group in df.groupby("industry"):
        codes = sorted(group["stock_code"].unique().tolist())
        if not codes:
            continue
        _write_codes(f"行业_{industry}", codes, date)
        count += 1
    print(f"  共 {count} 个行业池")


def generate_index(date: str):
    print(f"\n{'='*60}")
    print(f"  指数池生成 ({date})")
    print(f"{'='*60}")
    try:
        from qsearch.data.market import get_universe
    except ImportError:
        print("  ⚠️  无法导入 qsearch.market_data，跳过指数池")
        return

    index_pools = ["hs300", "csi500", "zz500", "csi1000", "csi2000", "sz50", "kc50"]
    count = 0
    for name in index_pools:
        try:
            codes = get_universe(name, date.replace("-", "-"))
            if codes:
                _write_codes(name, codes, date)
                count += 1
            else:
                print(f"  ⚠️  {name} 返回空，跳过")
        except Exception as e:
            print(f"  ⚠️  {name} 失败: {e}")
    print(f"  共 {count} 个指数池")


def list_concept_pools(date: str | None = None, max_n: int = 5) -> list[str]:
    """Return up to ``max_n`` concept pool names (e.g. ``['concept_xxx', ...]``)
    for the given ``date`` (YYYY-MM). Returns empty list if no universe files exist.
    """
    if not date:
        date = _resolve_date(None)
    if not UNIVERSE_DIR.exists():
        return []
    files = sorted(UNIVERSE_DIR.glob(f"concept_*_{date}.txt"), reverse=True)
    names = []
    for fp in files:
        name = fp.stem  # 'concept_xxx_2026-06'
        pool = "_".join(name.split("_")[:-1])  # 'concept_xxx'
        if pool not in names:
            names.append(pool)
        if len(names) >= max_n:
            break
    return names


def list_industry_pools(date: str | None = None, max_n: int = 5) -> list[str]:
    """Return up to ``max_n`` industry pool names (e.g. ``['行业_xxx', ...]``)
    for the given ``date`` (YYYY-MM). Returns empty list if no universe files exist.
    """
    if not date:
        date = _resolve_date(None)
    if not UNIVERSE_DIR.exists():
        return []
    files = sorted(UNIVERSE_DIR.glob(f"行业_*_{date}.txt"), reverse=True)
    names = []
    for fp in files:
        name = fp.stem  # '行业_xxx_2026-06'
        pool = "_".join(name.split("_")[:-1])  # '行业_xxx'
        if pool not in names:
            names.append(pool)
        if len(names) >= max_n:
            break
    return names


def _pool_size(pool: str, date: str) -> int:
    """Return the number of stocks in a pool (0 if file not found / unreadable).

    Reads from ``data/universe/{pool}_{YYYY-MM}.txt`` (one stock code per line).
    Used by R13 Item 3 to filter pools too small for reliable IC estimation.
    """
    fp = UNIVERSE_DIR / f"{pool}_{date}.txt"
    if not fp.exists():
        return 0
    try:
        return sum(1 for line in fp.read_text().splitlines() if line.strip())
    except Exception:
        return 0


def expand_cross_pools(
    base_pools: list[str],
    include_concept: bool = False,
    include_industry: bool = False,
    max_concept: int = 5,
    max_industry: int = 5,
    date: str | None = None,
    min_pool_size: int = 0,
) -> list[str]:
    """Expand a base pool list with concept/industry pools (opt-in).

    Args:
        base_pools: Base pool names (e.g. ``['csi500', 'hs300']``).
        include_concept: If True, append up to ``max_concept`` concept pools.
        include_industry: If True, append up to ``max_industry`` industry pools.
        max_concept: Max number of concept pools to add.
        max_industry: Max number of industry pools to add.
        date: YYYY-MM date label for universe file lookup (default: current month).
        min_pool_size: R13 Item 3 — drop concept/industry pools with fewer
            than this many stocks (default 0 = no filter). Base pools
            (``csi500``, ``hs300`` etc.) are exempt from this filter.

    Returns:
        Deduplicated list of pool names: base → concept → industry, in order.
    """
    if not date:
        date = _resolve_date(None)
    out: list[str] = []
    seen: set[str] = set()
    for p in base_pools:
        if p not in seen:
            out.append(p)
            seen.add(p)
    if include_concept:
        for p in list_concept_pools(date, max_n=max_concept):
            if p in seen:
                continue
            if min_pool_size > 0 and _pool_size(p, date) < min_pool_size:
                continue
            out.append(p)
            seen.add(p)
    if include_industry:
        for p in list_industry_pools(date, max_n=max_industry):
            if p in seen:
                continue
            if min_pool_size > 0 and _pool_size(p, date) < min_pool_size:
                continue
            out.append(p)
            seen.add(p)
    return out


def main():
    ap = argparse.ArgumentParser(description="一键生成/更新所有股票池文件")
    ap.add_argument("--type", choices=["all", "concept", "industry", "index"], default="all")
    ap.add_argument("--date", type=str, default=None,
                    help="月份标签，如 2026-06 （默认当前月）")
    args = ap.parse_args()

    date = _resolve_date(args.date)
    print(f"目标日期: {date}")
    print(f"universe 目录: {UNIVERSE_DIR}")

    if args.type in ("all", "concept"):
        generate_concept(date)
    if args.type in ("all", "industry"):
        generate_industry(date)
    if args.type in ("all", "index"):
        generate_index(date)

    print(f"\nDone. 文件写入 {UNIVERSE_DIR}")


if __name__ == "__main__":
    main()
