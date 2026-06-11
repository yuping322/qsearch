"""修正后的因子列表 — 将 float_market_cap 替换为 market_cap"""
FACTORS = [
    # Category 2: 小市值（修正 float_market_cap → market_cap）
    ("small_cap_premium", "rank(-1 * market_cap)", "category2_factor_investing"),
    ("small_cap_ind_neutral", "rank(indneutralize(-market_cap, industry))", "category2_factor_investing"),
    # Category 4: 聪明因子、风格轮动（修正）
    ("smart_factor_momentum_fixed", "rank(-1 * market_cap + ts_delta(close, 60) - ts_std(returns, 20))", "category4_rotation"),
    ("style_rotation_simple_fixed", "rank(ts_delta(close, 60)) + rank(-1 * pb) + rank(-1 * market_cap)", "category4_rotation"),
    # Category 3: 盈利质量分红修正
    ("earnings_quality_dividend_fixed", "rank(eps / close)", "category3_fundamental_quant"),
    # Category 7: 资产增长行业中性修正
    ("asset_growth_ind_neutral_fixed", "rank(indneutralize(-assets_yoy, industry))", "category7_special_situations"),
]
