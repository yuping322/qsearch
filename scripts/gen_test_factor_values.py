#!/usr/bin/env python3
"""Test: verify Evaluator can compute daily factor values from expressions."""
import sys, os, json, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qsearch.engine.evaluator import Evaluator
from qsearch.data.provider import DataProvider

dp = DataProvider()
ev = Evaluator(
    data_provider=dp,
    universe='csi500',
    start_date='2025-01-01',
    end_date='2025-03-01',
    horizon=5,
)

ev._ensure_data_loaded(5)
print("Data loaded:", ev._price_df.shape if ev._price_df is not None else None)
cols = list(ev._price_df.columns[:30]) if ev._price_df is not None else []
print("Columns:", cols)
print("Total columns:", len(cols))
if ev._price_df is not None:
    print("Date range:", ev._price_df['trade_date'].min(), "->", ev._price_df['trade_date'].max())
    print("N dates:", ev._price_df['trade_date'].nunique())
print()

p = ev._make_parse_wrapper()
test_formula = "rank(zscore(close))"
fv = p(test_formula, ev._price_df)
print("Formula:", test_formula)
print("Factor values shape:", fv.shape)
print("Values: min={:.4f}, max={:.4f}, mean={:.4f}".format(fv.min(), fv.max(), fv.mean()))

test_formula2 = "rank(zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"
fv2 = p(test_formula2, ev._price_df)
print()
print("Formula2 (complex LHB):")
print("Factor values shape:", fv2.shape)
print("NaN count:", fv2.isna().sum())
print("Values: min={:.4f}, max={:.4f}, mean={:.4f}".format(fv2.min(), fv2.max(), fv2.mean()))
print("SUCCESS: Factor value computation works!")
