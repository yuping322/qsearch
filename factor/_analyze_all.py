import pandas as pd
import numpy as np
import json, os

parquet_path = "/Users/yuping/Downloads/git/qsearch/factor/releases/v4_20260621_最优因子组合与策略发布/daily_data/FACTOR_SIGNALS_CSI500.parquet"

print("=== 1. 加载FACTOR_SIGNALS_CSI500.parquet ===")
df = pd.read_parquet(parquet_path)
print(f"行数: {len(df)}, 列数: {len(df.columns)}")
print(f"日期范围: {df['trade_date'].min()} ~ {df['trade_date'].max()}")
print(f"股票数: {df['stock_code'].nunique()}")
print(f"交易天数: {df['trade_date'].nunique()}")

factor_cols = [c for c in df.columns if c not in ('trade_date','stock_code','universe')]
print(f"\n因子列({len(factor_cols)}个):")
for c in factor_cols:
    print(f"  {c}: na={df[c].isna().mean():.2%}")

print("\n=== 2. 因子截面相关性 ===")
corr = df[factor_cols].corr(method='spearman')
high_corr = []
for i in range(len(factor_cols)):
    for j in range(i+1, len(factor_cols)):
        if abs(corr.iloc[i,j]) > 0.7:
            high_corr.append((factor_cols[i], factor_cols[j], corr.iloc[i,j]))
high_corr.sort(key=lambda x: -abs(x[2]))
print(f"高度相关对 (|r|>0.7): {len(high_corr)}")
for a,b,r in high_corr[:15]:
    print(f"  {a:35s} vs {b:35s} r={r:+.4f}")

print("\n=== 3. IC结果 ===")
ic_df = pd.read_csv("/Users/yuping/Downloads/git/qsearch/output/evaluation_ic_results.csv")
ic_5d = ic_df.sort_values('ic_5d', ascending=False)
print("Top 15 (IC_5d):")
for _, r in ic_5d.head(15).iterrows():
    print(f"  {r['factor']:35s} IC_5d={r['ic_5d']:+.5f} IR_5d={r['ir_5d']:+.4f} PR={r['pr_5d']:.4f}")

print("\n正向显著 (IC_5d>0.01):")
pos = ic_df[ic_df['ic_5d'] > 0.01].sort_values('ic_5d', ascending=False)
for _, r in pos.iterrows():
    print(f"  {r['factor']:35s} IC_5d={r['ic_5d']:+.5f} IR_5d={r['ir_5d']:+.4f} PR={r['pr_5d']:.4f}")

print("\n=== 4. 策略回测 ===")
mbt_path = "/Users/yuping/Downloads/git/qsearch/factor/多因子策略回测结果.json"
if os.path.exists(mbt_path):
    with open(mbt_path) as f:
        mbt_data = json.load(f)
    if isinstance(mbt_data, list):
        print(f"策略: {len(mbt_data)}")
        for s in mbt_data:
            name = s.get('name', s.get('strategy_name', '?'))
            sharpe = s.get('sharpe', s.get('sharpe_ratio', None))
            ann = s.get('annual_return', s.get('annualized_return', None))
            mdd = s.get('max_drawdown', s.get('max_dd', None))
            calmar = s.get('calmar', s.get('calmar_ratio', None))
            if isinstance(sharpe, (int, float)):
                print(f"  {name:35s} Sharpe={sharpe:.3f} 年化={ann:.2%} MDD={mdd:.2%} Calmar={calmar:.2f}")

print("\n=== 5. 因子master ===")
master = pd.read_csv("/Users/yuping/Downloads/git/qsearch/output/factor_master_export.csv")
top_sharpe = master.sort_values('sharpe', ascending=False)
print("Top 20 (Sharpe):")
for _, r in top_sharpe.head(20).iterrows():
    print(f"  {r['name']:30s} pool={r['pool']:8s} H={r['horizon']} IC={r['ic']:+.4f} Sharpe={r['sharpe']:.3f}")

print("\n=== 6. 最优策略 ===")
for rp in ["/Users/yuping/Downloads/git/qsearch/factor/最优策略报告.md","/Users/yuping/Downloads/git/qsearch/factor/因子综合分析报告.md"]:
    if os.path.exists(rp):
        with open(rp) as f:
            print(f"\n--- {os.path.basename(rp)} ---")
            print(f.read()[:2000])
