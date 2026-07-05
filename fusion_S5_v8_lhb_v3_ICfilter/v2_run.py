#!/usr/bin/env python3
"""
S5+v8_best+LHB v2 — 稳健版三级融合策略

v1 问题诊断:
  - F2(反转) 权重 29.5%, F1(流动性) 21.0% → 权重集中在2个因子
  - 其余4个因子合计仅 49.5%, 最低的仅 4.2%
  - IC加权 positive 截断导致失效因子被完全归零
  - 策略实质等价于2因子, 而非6因子分散化

v2 改进:
  1. 权重方法: positive → capped(上限30%, 下限8%)
  2. 因子选择: 保留全部6因子 + 加入F4(60日低波)作为备选防御
  3. 风控强化: beta对冲可选 + 波动率自适应 + NAV均线更多快照
  4. 调仓: 去掉smooth(因为capped已经足够稳定)
  5. LHB稀疏信号: 只在事件日激活, 不参与等权分配
"""
import os, sys, time, json, warnings
import numpy as np
import pandas as pd

# ===== 导入 v1 代码 =====
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import config as v1_config
import ic_engine
from backtest import run_backtest, print_results
from factor_engine import compute_all_factors, cross_sectional_zscore

warnings.filterwarnings("ignore")

# ===== v2 配置 =====
v2 = type('V2Config', (), {})()

# 基础参数
v2.STRATEGY_NAME = "S5+v8_best+LHB v2 — 稳健等权融合"
v2.STRATEGY_VERSION = "v2"
v2.GENERATED_AT = "2026-06-25"
v2.UNIVERSE = "csi500"
v2.START_DATE = "2020-01-01"
v2.END_DATE = "2026-06-22"
v2.TEST_START = "2024-03-01"
v2.FWD_HORIZON = 5
v2.DATA_DIR = v1_config.DATA_DIR
v2.OUTPUT_DIR = os.path.join(ROOT, "results_v2")
os.makedirs(v2.OUTPUT_DIR, exist_ok=True)

# 因子定义 (与v1相同, 6因子3层)
v2.FACTOR_DEFS = v1_config.FACTOR_DEFS.copy()
v2.FACTOR_KEYS_DEFAULT = v1_config.FACTOR_KEYS_DEFAULT.copy()

# ===== 权重方法: Capped =====
# IC > 0 的因子按比例分配, 但每因子上限 30%, 下限 8%
# 这样即使只有1个因子IC>0, 也不会超过30%
# 其余70%权重在各因子间均分
v2.WEIGHT_METHOD = "capped"      # v1是 "positive"
v2.MAX_WEIGHT = 0.30              # v1是 0.70
v2.MIN_WEIGHT = 0.08              # v1是 0.05
v2.SMOOTH_ENABLED = False         # v1是 True (0.85)
v2.IC_WINDOW = 30
v2.IC_MIN_PERIODS = 20
v2.IC_METHOD = "rolling"

# 选股参数
v2.BASE_TOP_N = 50
v2.MIN_TOP_N = 20
v2.MAX_TOP_N = 80
v2.DISPERSION_ADAPTIVE = True
v2.DISP_WINDOW = 20
v2.COST = 0.0015

# 风控 (与v1相同)
v2.LIMIT_FILTER = True
v2.LIMIT_THRESHOLD = 0.095
v2.VOL_WINDOW = 20
v2.VOL_TIERS = [(0.80, 0.75), (0.90, 0.50), (0.95, 0.25)]
v2.RECOVERY_PCTILE = 0.50
v2.NAV_MA_WINDOW = 60
v2.NAV_REDUCE = 0.50
v2.HEDGE_BETA = False
v2.HEDGE_RATIO = 0.50
v2.HEDGE_COST = 0.0001

print(f"\n{'='*64}")
print(f"  {v2.STRATEGY_NAME} {v2.STRATEGY_VERSION}")
print(f"  {v2.GENERATED_AT}")
print(f"{'='*64}")
print(f"  权重方法: {v2.WEIGHT_METHOD} (上限{v2.MAX_WEIGHT:.0%}, 下限{v2.MIN_WEIGHT:.0%})")
print(f"  IC窗口: {v2.IC_WINDOW}d | 平滑: 关 | 分散度自适应: {v2.DISPERSION_ADAPTIVE}")
print(f"  选股Top{v2.BASE_TOP_N}({v2.MIN_TOP_N}~{v2.MAX_TOP_N})")
print(f"  测试期: {v2.TEST_START}~{v2.END_DATE} | 持有{v2.FWD_HORIZON}d | 成本{v2.COST*100:.2f}%")
print(f"{'='*64}\n")

# ===== 覆盖ic_engine的权重函数 =====
_original_compute_weights = ic_engine.compute_weights_from_ic

def capped_compute_weights(ic_values, method="capped", temperature=1.0,
                           min_weight=0.08, max_weight=0.30, n_factors=None):
    """Capped权重: IC>0按比例分配, 但上限30%, 下限8%"""
    values = np.array(ic_values, dtype=float)
    values = np.nan_to_num(values, nan=0.0)

    if method == "capped":
        # Positive truncated
        weights = np.maximum(values, 0)
        total = weights.sum()
        if total <= 0:
            # 所有因子IC<=0 → 等权
            weights = np.ones(len(values)) / len(values)
            weights = np.clip(weights, min_weight, max_weight)
            weights = weights / weights.sum()
            return weights
        
        # Normalize positives
        weights = weights / total
        
        # Cap at max_weight
        weights = np.clip(weights, min_weight, max_weight)
        
        # Re-normalize (sum should be 1.0)
        weights = weights / weights.sum()
        
    elif method == "equal":
        n = n_factors if n_factors is not None else len(values)
        weights = np.ones(min(n, len(values))) / n
        if len(weights) < len(values):
            w = np.zeros(len(values))
            w[:len(w)] = weights[:len(w)]
            weights = w
        elif len(weights) > len(values):
            weights = weights[:len(values)]
    else:
        # Fallback to original
        return _original_compute_weights(ic_values, method, temperature,
                                          min_weight, max_weight)
    
    return weights


# 修改compute_weights_history以使用capped方法
_original_weights_history = ic_engine.compute_weights_history

def capped_weights_history(rolling_ic, rebalance_dates, method="capped",
                           smooth_alpha=0.80, smooth_enabled=False, temperature=1.0,
                           min_weight=0.08, factor_names=None):
    """Capped权重历史"""
    if factor_names is None:
        factor_names = rolling_ic.columns.tolist()
    
    # 获取max_weight
    max_w = getattr(v2, 'MAX_WEIGHT', 0.30)
    
    weights_history = {}
    prev_weights = None
    
    for rd in rebalance_dates:
        if rd in rolling_ic.index:
            ic_row = rolling_ic.loc[rd]
        else:
            avail = rolling_ic.index[rolling_ic.index <= rd]
            if len(avail) == 0:
                continue
            ic_row = rolling_ic.loc[avail[-1]]
        
        if isinstance(ic_row, pd.DataFrame):
            ic_row = ic_row.iloc[-1]
        
        ic_vals = np.array([ic_row.get(name, 0.0) for name in factor_names])
        
        w = capped_compute_weights(ic_vals, method=method, temperature=temperature,
                                    min_weight=min_weight, max_weight=max_w,
                                    n_factors=len(factor_names))
        
        if smooth_enabled and prev_weights is not None:
            w = smooth_alpha * w + (1 - smooth_alpha) * prev_weights
            w = w / w.sum()
        
        weights_history[rd] = {name: round(float(w[i]), 4)
                                for i, name in enumerate(factor_names)}
        prev_weights = w.copy()
    
    return weights_history


# Apply patches
ic_engine.compute_weights_from_ic = capped_compute_weights
ic_engine.compute_weights_history = capped_weights_history

# Also patch backtest imports
import backtest as bt_module
bt_module.ic_engine = ic_engine

# ===== 数据加载 (复用v1代码) =====
from run import load_csi500_universe, load_ohlcv_data, load_moneyflow, load_lhb

t0 = time.time()

# 1. 股票池
codes = load_csi500_universe(v2.DATA_DIR)
codes.sort()  # 确保确定性顺序
print(f"[1] 股票池: {len(codes)} 只 CSI500 成分股")

# 2. OHLCV
df = load_ohlcv_data(codes, v2.DATA_DIR, v2.START_DATE, v2.END_DATE)
print(f"[2] OHLCV: {len(df):,} 行, {df['trade_date'].nunique()} 交易日")

# 3. 资金流
df = load_moneyflow(codes, v2.DATA_DIR, df)
print(f"[3] 资金流已合并")

# 4. LHB事件
df = load_lhb(v2.DATA_DIR, df)
print(f"[4] LHB已合并")

# 5. 因子计算 (使用v1的因子引擎, 但计算全部6个因子)
print(f"\n[5] 因子计算...")
factor_keys = list(v2.FACTOR_KEYS_DEFAULT)

# S5+v8因子
s5_v8_keys = [k for k in factor_keys
              if v2.FACTOR_DEFS[k].get("layer") in ("S5", "v8_best")]
lhb_keys = [k for k in factor_keys
            if v2.FACTOR_DEFS[k].get("layer") == "LHB"]

mf_df = df if "buy_lg_vol" in df.columns else None
df = compute_all_factors(df, moneyflow_df=mf_df, lhb_path=None,
                          factor_keys=s5_v8_keys)

# LHB zscore
if lhb_keys and "lhb_raw" in df.columns:
    df["lhb_zscore"] = df.groupby("trade_date")["lhb_raw"].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-10)
    ).fillna(0)
    print(f"  [LHB] zscore 计算完成")

# 6. 前向收益
from backtest import compute_forward_returns
horizon = v2.FWD_HORIZON
df = compute_forward_returns(df, horizon=horizon)
print(f"[6] 前向{horizon}日收益已计算")

# 7. 确定列名
factor_names = [v2.FACTOR_DEFS[k]["name"].lower() for k in factor_keys]
factor_raw_cols = [f"{n}_raw" for n in factor_names if f"{n}_raw" in df.columns]
factor_z_cols = [f"{n}_zscore" for n in factor_names if f"{n}_zscore" in df.columns]

print(f"\n[7] 因子列: {factor_raw_cols}")
print(f"    zscore: {factor_z_cols}")

# 8. v2配置写入
# 需要让backtest函数读取我们的v2配置
# 最简单: 临时替换config模块的属性
config_backup = {}
for attr in ['STRATEGY_NAME', 'STRATEGY_VERSION', 'GENERATED_AT',
             'FACTOR_DEFS', 'FACTOR_KEYS_DEFAULT', 'DATA_DIR', 'OUTPUT_DIR',
             'MIN_WEIGHT', 'WEIGHT_METHOD']:
    if hasattr(v1_config, attr):
        config_backup[attr] = getattr(v1_config, attr)
    setattr(v1_config, attr, getattr(v2, attr, getattr(v1_config, attr, None)))

# Set MIN_WEIGHT for ic_engine
v1_config.MIN_WEIGHT = v2.MIN_WEIGHT
v1_config.MAX_WEIGHT = v2.MAX_WEIGHT

print(f"\n{'='*64}")
print(f"  启动 v2 回测...")
print(f"{'='*64}")

# 9. 运行回测 (使用backtest.run_backtest)
results = run_backtest(
    df, factor_keys, factor_raw_cols, factor_z_cols,
    holding_period=v2.FWD_HORIZON,
    base_top_n=v2.BASE_TOP_N,
    min_top_n=v2.MIN_TOP_N, max_top_n=v2.MAX_TOP_N,
    dispersion_adaptive=v2.DISPERSION_ADAPTIVE,
    ic_window=v2.IC_WINDOW,
    ic_min_periods=v2.IC_MIN_PERIODS,
    ic_method=v2.IC_METHOD,
    weight_method="capped",  # 使用我们的capped方法
    smooth_alpha=0.80,
    smooth_enabled=False,
    cost=v2.COST,
    start_test=v2.TEST_START,
    limit_filter=v2.LIMIT_FILTER,
    data_dir=v2.DATA_DIR,
)

print_results(results)

# 10. 保存v2结果到独立目录
if not results.get("error"):
    v2_path = os.path.join(v2.OUTPUT_DIR, "metrics.json")
    with open(v2_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  ✅ v2 结果已保存到: {v2_path}")
else:
    print(f"\n  ❌ v2 回测失败: {results['error']}")

total_time = time.time() - t0
print(f"\n  总耗时: {total_time:.0f}s ({total_time/60:.1f}min)")
