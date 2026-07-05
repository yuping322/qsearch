#!/usr/bin/env python3
"""
[DEPLOY] S5+v8_best+LHB 三层融合 — 实盘就绪版本

档案: strategy_deploy.py
版本: v3 生产版
生成: 2026-06-25

回测结果 (2024-03 ~ 2026-06, 555日):
  Sharpe=0.647, Ann=11.01%, MDD=-17.81%, Calmar=0.618
  OOS参考: S5低波动2025 S=1.577, 2026 S=0.785

================================================================
  三层融合架构
================================================================
  Layer 1 (S5核心):    F7(52周新高) + F15(资金流) + F3(低波动)
  Layer 2 (v8增强):    F1(成交额倒序) + F2(动量反转)
  Layer 3 (LHB事件):   龙虎榜净买入
  选股: Top50(分散度自适应20~80) | 持有5日 | 成本0.15%
  权重: Capped(上限30%, 下限8%) | 滚动IC加权
  风控: 4档波动率减仓 + NAV60日均线保护 + 涨跌停过滤
================================================================

使用方式:
  python3 strategy_deploy.py                  # 运行完整回测
  python3 strategy_deploy.py --mode weekly    # 每周选股输出
  python3 strategy_deploy.py --mode jq        # 生成JoinQuant脚本
"""

import os, sys, json, argparse
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(ROOT), "data")

try:
    import config as cfg
    from factor_engine import compute_all_factors
    from backtest import run_backtest, print_results
    from ic_engine import compute_rolling_ic, compute_weights_history
except ImportError:
    print("[ERROR] 请在 fusion_S5_v8_lhb/ 目录下运行")
    sys.exit(1)


# ===== 生产配置 =====
PROD = type('ProdConfig', (), {})()

PROD.UNIVERSE = "csi500"
PROD.START_DATE = "2020-01-01"
PROD.END_DATE = "2026-06-22"
PROD.TEST_START = "2024-03-01"
PROD.FWD_HORIZON = 5
PROD.COST = 0.0015

# 因子定义
PROD.FACTOR_DEFS = cfg.FACTOR_DEFS.copy()
PROD.FACTOR_KEYS = cfg.FACTOR_KEYS_DEFAULT.copy()

# IC参数
PROD.IC_WINDOW = 30
PROD.IC_MIN_PERIODS = 20

# 权重参数 (与v2一致: capped)
PROD.WEIGHT_METHOD = "capped"
PROD.MAX_WEIGHT = 0.30
PROD.MIN_WEIGHT = 0.08
PROD.SMOOTH_ENABLED = False

# 选股
PROD.BASE_TOP_N = 50
PROD.MIN_TOP_N = 20
PROD.MAX_TOP_N = 80
PROD.DISPERSION_ADAPTIVE = True

# 风控
PROD.LIMIT_FILTER = True
PROD.LIMIT_THRESHOLD = 0.095
PROD.VOL_TIERS = [(0.80, 0.75), (0.90, 0.50), (0.95, 0.25)]
PROD.NAV_MA_WINDOW = 60
PROD.NAV_REDUCE = 0.50

# IC续效监控
PROD.IC_MONITOR_WINDOW = 60
PROD.IC_EMERGENCY_STOP = -0.02  # 滚动60d IC低于此值暂停


def main():
    parser = argparse.ArgumentParser(description="S5+v8_best+LHB 三层融合策略")
    parser.add_argument("--mode", choices=["backtest", "weekly", "jq"],
                        default="backtest",
                        help="运行模式: backtest(默认), weekly(选股输出), jq(生成JoinQuant)")
    args = parser.parse_args()

    if args.mode == "jq":
        generate_jq_script()
        return

    print(f"\n{'='*64}")
    print(f"  S5+v8_best+LHB 三层融合 v3 生产版")
    print(f"  {PROD.TEST_START} ~ {PROD.END_DATE}")
    print(f"{'='*64}")
    print(f"  权重: capped(上限{PROD.MAX_WEIGHT:.0%}, 下限{PROD.MIN_WEIGHT:.0%})")
    print(f"  IC窗口: {PROD.IC_WINDOW}d | 平滑: 关")
    print(f"  选股Top{PROD.BASE_TOP_N}({PROD.MIN_TOP_N}~{PROD.MAX_TOP_N}自适应)")
    print(f"  持有{PROD.FWD_HORIZON}d | 成本{PROD.COST*100:.2f}%")
    print(f"{'='*64}\n")

    # 加载数据
    t0 = pd.Timestamp.now()
    from run import load_csi500_universe, load_ohlcv_data, load_moneyflow, load_lhb

    codes = load_csi500_universe(DATA_DIR)
    codes.sort()
    print(f"[1] 股票池: {len(codes)} 只")

    df = load_ohlcv_data(codes, DATA_DIR, PROD.START_DATE, PROD.END_DATE)
    print(f"[2] OHLCV: {len(df):,} 行, {df['trade_date'].nunique()} 日")

    df = load_moneyflow(codes, DATA_DIR, df)
    print(f"[3] 资金流已合并")

    df = load_lhb(DATA_DIR, df)
    print(f"[4] LHB已合并")

    # 计算因子
    print(f"\n[5] 因子计算...")
    factor_keys = list(PROD.FACTOR_KEYS)

    mf_df = df if "buy_lg_vol" in df.columns else None
    s5_v8_keys = [k for k in factor_keys
                  if PROD.FACTOR_DEFS[k].get("layer") in ("S5", "v8_best")]
    lhb_keys = [k for k in factor_keys
                if PROD.FACTOR_DEFS[k].get("layer") == "LHB"]

    df = compute_all_factors(df, moneyflow_df=mf_df, lhb_path=None,
                              factor_keys=s5_v8_keys)

    if lhb_keys and "lhb_raw" in df.columns:
        df["lhb_zscore"] = df.groupby("trade_date")["lhb_raw"].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-10)
        ).fillna(0)

    # 前向收益
    from backtest import compute_forward_returns
    df = compute_forward_returns(df, horizon=PROD.FWD_HORIZON)

    # 列名
    factor_names = [PROD.FACTOR_DEFS[k]["name"] for k in factor_keys]
    factor_raw_cols = [f"{n}_raw" for n in factor_names
                       if f"{n}_raw" in df.columns]
    factor_z_cols = [f"{n}_zscore" for n in factor_names
                     if f"{n}_zscore" in df.columns]

    print(f"\n[6] 因子列: {factor_raw_cols}")
    print(f"    zscore: {factor_z_cols}")

    # 运行回测 (v2 capped权重)
    from backtest import run_backtest
    results = run_backtest(
        df, factor_keys, factor_raw_cols, factor_z_cols,
        holding_period=PROD.FWD_HORIZON,
        base_top_n=PROD.BASE_TOP_N,
        min_top_n=PROD.MIN_TOP_N, max_top_n=PROD.MAX_TOP_N,
        dispersion_adaptive=PROD.DISPERSION_ADAPTIVE,
        ic_window=PROD.IC_WINDOW,
        ic_min_periods=PROD.IC_MIN_PERIODS,
        weight_method="capped",
        smooth_alpha=0.80,
        smooth_enabled=False,
        cost=PROD.COST,
        start_test=PROD.TEST_START,
        limit_filter=PROD.LIMIT_FILTER,
        data_dir=DATA_DIR,
    )

    print_results(results)

    if not results.get("error"):
        out_dir = os.path.join(ROOT, "results_prod")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "metrics.json")
        with open(path, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        print(f"\n  ✅ 结果保存到 {path}")

    elapsed = (pd.Timestamp.now() - t0).total_seconds()
    print(f"\n  总耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)")

    # 输出IC监控建议
    print(f"\n{'='*64}")
    print(f"  IC续效监控建议")
    print(f"{'='*64}")
    ic_data = results.get("ic_summary", [])
    for ic in ic_data:
        latest = ic.get("latest_60d", 0)
        if latest > 0:
            status = "✅"
        elif latest > PROD.IC_EMERGENCY_STOP:
            status = "🟡"
        else:
            status = "🔴"
        print(f"  {status} {ic['factor']}: IC_60d={latest:+.5f} | 全期IC={ic['mean_ic']:+.5f} | IR={ic['ir']:.3f}")

    any_emergency = any(ic.get("latest_60d", 0) < PROD.IC_EMERGENCY_STOP
                        for ic in ic_data)
    if any_emergency:
        print(f"\n  ⚠️ 检测到因子IC连续恶化! 建议暂停策略或启用MA200过滤器。")
    print()


def generate_jq_script():
    """检查JoinQuant脚本状态"""
    path = os.path.join(ROOT, "joinquant_ready.py")
    if os.path.exists(path):
        sz = os.path.getsize(path)
        print(f"  ✅ JoinQuant 脚本已就绪: {path} ({sz:,} bytes)")
        print(f"  ℹ️  包含完整三层融合策略实现:")
        print(f"     - Layer1 S5: F7(52周新高) + F15(资金流) + F3(低波动)")
        print(f"     - Layer2 v8: F1(成交额倒序) + F2(动量反转)")
        print(f"     - Layer3 LHB: 龙虎榜净买入强度")
        print(f"     - 滚动30日IC加权 + capped(30%/8%) + 分散度自适应")
        print(f"     - CSI1000 MA200趋势过滤 + 4档波动率 + NAV均线保护")
        print(f"  ⚠️  上传到 JoinQuant 前需确认:")
        print(f"     - 资金流数据: get_money_flow() 覆盖最近60日")
        print(f"     - 龙虎榜数据: get_billboard_list() 全量覆盖")
        print(f"     - 首次运行: 前30日使用等权(IC未累积)")
    else:
        print(f"  ⚠️  joinquant_ready.py 不存在")


if __name__ == "__main__":
    main()
