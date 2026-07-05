# M6_积极Alpha — 验证脚本
# 可在 JoinQuant / BigQuant / RiceQuant 上直接运行
#
# 调仓: 每5个交易日, Top 10% = 约50只
# 数据: OHLCV + MoneyFlow

def m6_signal(df):
    \"\"\"M6_积极Alpha 信号计算\"\"\"
    close = df['close']
    high = df['high']
    vwap = df['vwap']
    pct_chg = close.pct_change()
    mf_buy = df['buy_lg_vol']
    mf_sell = df['sell_lg_vol']
    mf_net = df['net_mf_vol']

    # F15 资金流强度 (30%)
    mf_total = mf_buy.abs() + mf_sell.abs()
    f15 = mf_buy.abs() / mf_total.where(mf_total > 0, 1)

    # F7 52周新高 (30%)
    high_252 = high.rolling(252).max()
    f7 = close / high_252

    # F10 AntiBeta (20%)
    ret = pct_chg
    bench = df.get('benchmark_pct', pct_chg)
    cov = ret.rolling(60).cov(bench)
    var = bench.rolling(60).var()
    f10 = -cov / var.where(var > 0, 1)

    # MF_Composite 资金流复合 (20%)
    buy_ratio = mf_buy.abs() / mf_total.where(mf_total > 0, 1)
    mf_net_5 = mf_net.rolling(5).sum()
    mf_composite = (buy_ratio.rank(pct=True) +
                   (-mf_sell).rank(pct=True) +
                   mf_net_5.rank(pct=True))

    # 加权合成
    score = (f15.rank(pct=True) * 0.30 +
            f7.rank(pct=True) * 0.30 +
            f10.rank(pct=True) * 0.20 +
            mf_composite.rank(pct=True) * 0.20)
    return score.rank(pct=True)  # > 0.9 = Top 10%
