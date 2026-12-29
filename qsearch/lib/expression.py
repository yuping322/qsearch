"""Factor Expression Parser — QuantGPT
Copyright (c) 2026 Miasyster. Licensed under the MIT License.
https://github.com/Miasyster/QuantGPT

Parses simple factor expressions and returns callables
that operate on DataFrames.

Supported operations:
- rank(col)           : cross-sectional rank
- zscore(col)         : cross-sectional z-score standardization
- sign(col)           : sign function
- log(col)            : natural log
- abs(col)            : absolute value
- scale(col)          : standardize to [0, 1] range
- tanh(col)           : hyperbolic tangent
- sigmoid(col)        : logistic sigmoid (1/(1+exp(-x)))
- exp(col)            : exponential (capped to avoid overflow)
- sqrt(col)           : square root (negative values clipped to 0)
- ts_mean(col, N)     : rolling mean over N periods
- ts_std(col, N)      : rolling std over N periods
- ts_max(col, N)      : rolling max over N periods
- ts_min(col, N)      : rolling min over N periods
- ts_sum(col, N)      : rolling sum over N periods
- ts_shift(col, N)    : shift values by N periods (positive=lag, negative=lead)
- ts_delta(col, N)    : N-period change
- ts_rank(col, N)     : rolling percentile rank (returns 0~1, e.g. 0.8 means top 80%)
- ts_argmax(col, N)   : position of max in rolling window
- ts_argmin(col, N)   : position of min in rolling window
- ts_corr(col1, col2, N) : rolling correlation
- ts_cov(col1, col2, N)  : rolling covariance
- decay_linear(col, N) : linear decay weights over N periods
- product(col, N)     : rolling product over N periods
- power(base, exp)    : power operation (base ** exp)
- sign_power(base, exp) : sign(base) * (abs(base) ** exp)
- max(a, b)           : element-wise maximum
- min(a, b)           : element-wise minimum
- clip(expr, lo, hi)  : clip values to [lo, hi] range
- where(cond, t, f)   : conditional selection (t if cond else f)
- indneutralize(col, industry) : industry neutralization (placeholder)
- ts_av_diff(col, N)  : deviation from rolling mean (col - ts_mean(col, N))
- ts_zscore(col, N)   : rolling z-score ((col - ts_mean) / ts_std over N periods)
- trade_when(cond, alpha, hold_val) : conditional signal — use alpha when cond is true, else hold last value (initial=hold_val)
- group_rank(col, group) : cross-sectional rank within group (e.g., group_rank(close, industry))
- group_zscore(col, group) : cross-sectional z-score within group
Technical indicators:
- ema(col, N)         : exponential moving average (span=N)
- sma(col, N)         : simple moving average (alias for ts_mean)
- wma(col, N)         : weighted moving average (linear decay)
- rsi(col, N)         : Relative Strength Index (0~100)
- macd(col, N)        : MACD histogram (fast=N/2, slow=N, signal=N/4)
- obv(price, volume)  : On-Balance Volume (cumulative; price direction × volume). 2-arg, no window.
- vpd(price, volume, N): Volume-Price Divergence: rolling mean of (sign(Δprice) - sign(Δvolume)) over N days. Detects directional disagreement.
- atr(N)              : Average True Range (uses high/low/close columns)
- boll_upper(col, N)  : Bollinger Band upper (mean + 2*std)
- boll_lower(col, N)  : Bollinger Band lower (mean - 2*std)
- boll_mid(col, N)    : Bollinger Band middle (rolling mean)
- Arithmetic: +, -, *, /, ^
- Comparison: >, <, >=, <=, ==, !=
- Logical: and, or, &, |

Special variables:
- vwap                : volume-weighted average price
- adv{N}              : N-day average daily volume (e.g., adv20)
- returns             : daily returns
- cap                 : market capitalization
- day                 : day of month (1-31)
- weekday             : day of week (0=Monday, 4=Friday)
- month               : month (1-12)

Fundamental data variables (quarterly financials, aligned to daily via pubDate):
  Profitability:
  - roe              : 平均净资产收益率
  - np_margin        : 净利润率
  - gp_margin        : 毛利率
  - net_profit       : 净利润(元)
  - eps_ttm          : 每股收益(TTM)
  - revenue          : 营业收入(元)
  - total_share      : 总股本
  - float_share      : 流通股本
  Growth:
  - yoy_ni           : 净利润同比增长率
  - yoy_equity       : 净资产同比增长率
  - yoy_asset        : 总资产同比增长率
  - yoy_pni          : 归母净利润同比增长率
  Balance sheet:
  - current_ratio    : 流动比率
  - debt_ratio       : 资产负债率
  - equity_multiplier: 权益乘数
  Operations:
  - asset_turnover   : 总资产周转率
  - inv_turnover     : 存货周转率
  - dupont_roe       : 杜邦分析ROE
  - dupont_asset_turn: 杜邦资产周转率
  Cash flow:
  - cfo_to_np        : 经营现金流/净利润
  Valuation (derived from close + fundamental):
  - pe               : 市盈率 (close * total_share / net_profit)
  - pb               : 市净率
  - ps               : 市销率 (close * total_share / revenue)

Operator aliases (for Alpha101 compatibility):
- delta(col, N)       : alias for ts_delta
- delay(col, N)       : alias for ts_shift
- covariance(col1, col2, N) : alias for ts_cov
- correlation(col1, col2, N) : alias for ts_corr
- IndNeutralize(col, industry) : alias for indneutralize

Syntax extensions:
- Ternary operator: (condition ? true_value : false_value)
- Power operator: base ^ exponent (equivalent to power(base, exponent))
"""

import logging
import re
from typing import Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


_WQ_OPERATORS = {
    'rank', 'zscore', 'scale', 'group_rank', 'group_zscore',
    'abs', 'sign', 'log', 'sqrt',
    'power', 'sign_power',
    'max', 'min',
    'ts_mean', 'ts_std', 'ts_max', 'ts_min', 'ts_sum',
    'ts_shift', 'ts_delta', 'ts_rank', 'ts_argmax', 'ts_argmin',
    'decay_linear', 'product', 'ts_av_diff',
    'ts_corr', 'ts_cov',
    'where', 'trade_when',
    'indneutralize',
}

_LOCAL_ONLY_OPERATORS = {
    'tanh', 'sigmoid', 'exp', 'negate', 'ts_zscore', 'clip',
    'ema', 'sma', 'wma', 'rsi', 'macd', 'obv', 'vpd', 'atr',
    'boll_upper', 'boll_lower', 'boll_mid', 'indneutralize',
    'weighted_ts_corr', 'quantile',
}

_WQ_COLUMNS = {'open', 'high', 'low', 'close', 'volume', 'market_cap'}
_WQ_SPECIAL_VARS = {'vwap', 'returns', 'cap'}

_WQ_FUNDAMENTAL_FIELDS = {
    'earnings', 'ebit', 'ebitda', 'sales', 'revenue', 'equity', 'debt',
    'assets', 'liabilities', 'capex', 'cash_flow', 'book_value',
    'dividends', 'net_income', 'operating_income', 'free_cash_flow',
    'total_debt', 'cash_and_equivalents', 'accounts_receivable',
    'inventory', 'goodwill', 'intangibles', 'shares_outstanding',
    'enterprise_value', 'net_debt',
}

_WQ_ANALYST_FIELDS = {
    'est_eps', 'est_revenue', 'est_ebitda', 'est_growth',
    'price_target', 'recommendation',
    'fam_score', 'fam_growth', 'fam_value', 'fam_quality', 'fam_sentiment',
    'fam_roe_rank', 'fam_growth_rank', 'fam_value_rank',
}

_WQ_MDF_FIELDS = {
    'mdf_oey', 'mdf_gry', 'mdf_pbk', 'mdf_eg3', 'mdf_sg3',
    'mdf_ep', 'mdf_bp', 'mdf_sp', 'mdf_cfp', 'mdf_dp',
    'mdf_ey', 'mdf_roic', 'mdf_quality', 'mdf_leverage',
}

_WQ_NEWS_SENTIMENT_FIELDS = {
    'snt_buzz', 'snt_buzz_ret', 'snt_bullish', 'snt_bearish',
    'snt_sentiment', 'snt_volume', 'snt_score',
}

_WQ_OPTIONS_FIELDS = {
    'pcr_oi', 'pcr_oi_all', 'pcr_vol', 'pcr_vol_all',
    'implied_volatility', 'implied_volatility_call', 'implied_volatility_put',
    'implied_volatility_slope', 'implied_volatility_skew',
    'option_volume', 'open_interest',
}

_WQ_RELATIONSHIP_FIELDS = {
    'rel_num_cust', 'rel_num_supp', 'rel_ret_cust', 'rel_ret_supp',
    'rel_momentum', 'rel_volume',
    'short_interest', 'short_sale_cost', 'short_ratio',
    'insider_buy', 'insider_sell', 'institutional_ownership',
    'top10_inst_change',
}

# P1.6 (2026-06-05): extend field whitelist with fields that were
# silently rejected at parse time even though data loading exists.
# Verified 2026-06-05: data/alpha_zoo.db has 0 factors using any of
# these because `parse_expression('rank(margin_sell_amount)')` raises
# "Unknown column or variable". Adding them here unlocks the P1.6
# money-flow / industry templates. The actual data still needs to be
# in the parquet; the parser only enforces name validity.
#
# Bug 1.6 fix: ``big_order_net_pct`` is deliberately NOT included —
# it is in ``NO_DATA_SOURCE_FIELDS`` (diff/data.py) because the
# production money-flow cache has no ``big_order`` parquet and the
# fetcher only covers 20 hardcoded stocks. Accepting it at parse
# time while the evaluator returns 0.0 is a silent foot-gun; the
# field must be added back here once production data is available.
_WQ_MONEYFLOW_FIELDS = {
    # Bug 1.6 fix (2026-06-06): big_order_net_pct removed — it was in
    # NO_DATA_SOURCE_FIELDS (diff/data.py) because the production
    # money-flow cache had no big_order parquet. As of 2026-06-13 the
    # tushare moneyflow data covers 5392 stocks, so the field can be
    # re-enabled at parse time even if the P5 loader still zero-fills it.
    'big_order_net_pct', # 大单资金净流入占比, re-enabled 2026-06-13
    'margin_sell_amount', # 融券卖出额
    'industry',           # 行业分组 (also used by indneutralize)
}
_WQ_EXTENDED_FIELDS = (
    _WQ_FUNDAMENTAL_FIELDS | _WQ_ANALYST_FIELDS | _WQ_MDF_FIELDS |
    _WQ_NEWS_SENTIMENT_FIELDS | _WQ_OPTIONS_FIELDS |
    _WQ_RELATIONSHIP_FIELDS | _WQ_MONEYFLOW_FIELDS
)

_WQ_NEWS_PREFIXES = ('nws12_', 'nws24_', 'nws_', 'snt_')
_WQ_GROUP_PREFIXES = ('indclass.', 'ind.', 'sector.', 'subindustry.')

_LOCAL_ONLY_COLUMNS = {
    'amount', 'pct_change', 'float_market_cap', 'turnover_rate', 'shares',
}

_WQ_REMOTE_ONLY_OPS = {
    'vector_neut': (2, 2, 'vector_neut(alpha, risk_factor)'),
    'humpdecay': (2, 3, 'humpdecay(x, p) or humpdecay(x, p, relative)'),
    'days_from_last_change': (1, 1, 'days_from_last_change(x)'),
    'last_diff_value': (1, 2, 'last_diff_value(x) or last_diff_value(x, default)'),
    'group_neutralize': (2, 2, 'group_neutralize(x, group)'),
    'group_mean': (2, 2, 'group_mean(x, group)'),
    'group_vector_neut': (2, 2, 'group_vector_neut(x, group)'),
    'ts_regression': (4, 5, 'ts_regression(y, x, d, lag, rettype)'),
    'ts_decay_exp_window': (2, 3, 'ts_decay_exp_window(x, d, factor)'),
    'ts_ir': (2, 2, 'ts_ir(x, d)'),
    'ts_skewness': (2, 2, 'ts_skewness(x, d)'),
    'ts_kurtosis': (2, 2, 'ts_kurtosis(x, d)'),
    'ts_backfill': (2, 2, 'ts_backfill(x, d)'),
    'pasteurize': (1, 1, 'pasteurize(x)'),
    'bucket': (2, 3, 'bucket(x, n) or bucket(x, range, n)'),
    'vec_avg': (1, None, 'vec_avg(x, ...)'),
    'vec_sum': (1, None, 'vec_sum(x, ...)'),
    'vec_max': (1, None, 'vec_max(x, ...)'),
    'vec_min': (1, None, 'vec_min(x, ...)'),
    'vec_count': (1, None, 'vec_count(x, ...)'),
    'vec_range': (1, None, 'vec_range(x, ...)'),
    'vec_stddev': (1, None, 'vec_stddev(x, ...)'),
    'vec_skewness': (1, None, 'vec_skewness(x, ...)'),
    'vec_kurtosis': (1, None, 'vec_kurtosis(x, ...)'),
    'vec_ir': (1, None, 'vec_ir(x, ...)'),
    'vec_norm': (1, None, 'vec_norm(x, ...)'),
    'vec_percentage': (2, None, 'vec_percentage(x, x1, ...)'),
    'vec_choose': (2, None, 'vec_choose(n, x1, ...)'),
}

_WQ_OPERATORS = _WQ_OPERATORS | set(_WQ_REMOTE_ONLY_OPS.keys())

_WQ_REPLACEMENTS = {
    'tanh': 'sign_power(x, 0.5) 或 x / (1 + abs(x))',
    'sigmoid': 'rank(x) 或 1 / (1 + power(2.718, -x))',
    'exp': 'power(2.718, x)',
    'clip': 'max(lo, min(hi, x))',
    'ema': 'decay_linear(x, N)',
    'sma': 'ts_mean(x, N)',
    'wma': 'decay_linear(x, N)',
    'ts_zscore': '(x - ts_mean(x, N)) / ts_std(x, N)',
    'amount': 'vwap (= amount/volume)',
    'pct_change': 'returns',
    'turnover_rate': 'volume / adv20',
    'float_market_cap': 'market_cap',
}

_WQ_UNIT_PATTERNS = [
    (re.compile(r'(?:close|open|high|low|volume|vwap|market_cap|adv\d+)\s*[+\-]\s*\d+\.?\d*(?!\s*\*)'),
     "WQ 量纲错误：不得将常数与价格/量做加减。去掉 epsilon（如 +0.0001），WQ 内部处理零值"),
    (re.compile(r'close\s*/\s*ts_(?:delay|shift)\s*\(\s*close\s*,\s*\d+\s*\)\s*-\s*1'),
     "WQ 量纲错误：close/ts_delay(close,N)-1 → 改用 ts_delta(close,N)/ts_delay(close,N)"),
]


class ExpressionParser:
    """Parse factor expressions into callable functions.

    mode='wq'   — only WQ BRAIN compatible operators and columns (for submission)
    mode='local' — all operators and columns (default, for local research)
    """

    MAX_WINDOW = 500
    MAX_DEPTH = 100
    MAX_EXPRESSION_LENGTH = 1000

    def __init__(
        self,
        mode: str = "local",
        *,
        strict_causal: bool = True,
        extra_fields: object | None = None,
    ):
        if mode not in ("wq", "local"):
            raise ValueError(f"未知模式：{mode!r}，支持 'wq' 或 'local'")
        self.mode = mode
        self.strict_causal = bool(strict_causal)
        self.extra_fields: frozenset[str] = (
            frozenset(str(f).strip().lower() for f in extra_fields if str(f).strip())
            if extra_fields is not None
            else frozenset()
        )

    # Pattern: func_name(args)
    _FUNC_PATTERN = re.compile(
        r'^(\w+)\((.+)\)$'
    )

    # Operator aliases for compatibility with Alpha101 and other factor libraries
    _OPERATOR_ALIASES = {
        'delta': 'ts_delta',
        'delay': 'ts_shift',
        'covariance': 'ts_cov',
        'correlation': 'ts_corr',
        'IndNeutralize': 'indneutralize',  # Alpha101 uses capital I
        'av_diff': 'ts_av_diff',
        'stddev': 'ts_std',
        'ts_stddev': 'ts_std',
        'ts_decay_linear': 'decay_linear',
        'ts_product': 'product',
        'ts_std_dev': 'ts_std',
        'ts_delay': 'ts_shift',
        'ts_covariance': 'ts_cov',
        'ts_arg_max': 'ts_argmax',
        'ts_arg_min': 'ts_argmin',
        'ts_sign': 'sign',
        'ts_skewness': 'skew',
        'ts_kurtosis': 'kurt',
        'ts_median': 'med',
        'median': 'med',
        'ts_variance': 'vari',
        'ts_autocorr': 'autocorr',
    }

    # Special variable mappings (computed from DataFrame columns)
    _SPECIAL_VARS = {
        'vwap': lambda df: df['vwap'] if 'vwap' in df.columns else (df['amount'] / df['volume'].replace(0, np.nan) if 'amount' in df.columns else df['close']),
        'returns': lambda df: df.groupby('stock_code')['close'].pct_change(fill_method=None) if 'stock_code' in df.columns else df['close'].pct_change(fill_method=None),
        'cap': lambda df: (
            df['market_cap'] if 'market_cap' in df.columns
            else df['total_mv'] if 'total_mv' in df.columns
            else df['circ_mv'] if 'circ_mv' in df.columns
            else df['close'] * df['shares'] if 'shares' in df.columns
            else df['close']
        ),
        'day': lambda df: pd.Series(df['trade_date'].dt.day, index=df.index, dtype=float),
        'weekday': lambda df: pd.Series(df['trade_date'].dt.weekday, index=df.index, dtype=float),  # 0=Mon, 4=Fri
        'month': lambda df: pd.Series(df['trade_date'].dt.month, index=df.index, dtype=float),
        'limit_up_flag': lambda df: ExpressionParser._calc_limit_flag(df, direction=1),
        'limit_down_flag': lambda df: ExpressionParser._calc_limit_flag(df, direction=-1),
    }

    # Cross-sectional operators that need per-date grouping.
    # These are handled specially in _build_function() — they are NOT in _UNARY_OPS.
    _CROSS_SECTIONAL_OPS = {'rank', 'zscore', 'scale', 'normalize'}

    @staticmethod
    def _calc_limit_flag(df: "pd.DataFrame", direction: int = 1) -> "pd.Series":
        """Board-aware A-share limit-up/down flag (10% main, 20% ChiNext/STAR, 30% BSE, 5% ST)."""
        if 'stock_code' not in df.columns or 'close' not in df.columns:
            return pd.Series(0.0, index=df.index)
        ret = df.groupby('stock_code')['close'].pct_change(fill_method=None)
        sc = df['stock_code'].astype(str).str.strip().str.upper()
        code6 = sc.str.extract(r'(\d{6})', expand=False).fillna('')
        thresh = pd.Series(0.098, index=df.index, dtype=float)
        star_mask = code6.str.startswith(('688', '689'))
        chinext_mask = code6.str.startswith(('300', '301'))
        if 'trade_date' in df.columns:
            td = pd.to_datetime(df['trade_date'], errors='coerce')
            if getattr(td.dt, 'tz', None) is not None:
                td = td.dt.tz_localize(None)
            chinext_20_mask = chinext_mask & (td >= pd.Timestamp('2020-08-24'))
        else:
            chinext_20_mask = chinext_mask
        thresh = thresh.where(~(star_mask | chinext_20_mask), 0.195)
        thresh = thresh.where(~(sc.str.endswith('.BJ') | code6.str.startswith(('8', '4', '92'))), 0.295)
        if 'is_st' in df.columns:
            st_mask = df['is_st'].eq(True)
            thresh = thresh.where(~st_mask, 0.048)
        if direction >= 0:
            return (ret >= thresh).astype(float)
        return (ret <= -thresh).astype(float)

    # Supported unary functions (column -> Series)
    _UNARY_OPS = {
        'log': lambda s: np.log(s.clip(lower=1e-10)),
        'abs': lambda s: s.abs(),
        'sign': lambda s: np.sign(s),
        'tanh': lambda s: np.tanh(s),
        'sigmoid': lambda s: 1.0 / (1.0 + np.exp(-s.astype(np.float64).clip(-80, 80))),
        # BUG-AUDIT: the previous bound of 500 overflowed float32
        # (np.exp(500) ~ 1.4e217, float32 max ~3.4e38). Use 80
        # (well below float32 exp-safety limit ~88.7) and cast to float64
        # so the input dtype cannot re-introduce overflow.
        'exp': lambda s: np.exp(s.astype(np.float64).clip(upper=80.0)),
        'sqrt': lambda s: np.sqrt(s.clip(lower=0)),
        'negate': lambda s: -s,
    }

    # Technical indicator helpers (standalone functions, not lambdas)
    @staticmethod
    def _calc_rsi(s: "pd.Series", w: int) -> "pd.Series":
        delta = s.diff()
        gain = delta.clip(lower=0).rolling(w, min_periods=1).mean()
        loss = (-delta.clip(upper=0)).rolling(w, min_periods=1).mean()
        rs = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def _calc_macd(s: "pd.Series", w: int) -> "pd.Series":
        # w is slow period; fast = w//2, signal = w//4 (min 2)
        fast = max(2, w // 2)
        signal = max(2, w // 4)
        ema_fast = s.ewm(span=fast, adjust=False).mean()
        ema_slow = s.ewm(span=w, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        return macd_line - signal_line  # histogram

    @staticmethod
    def _calc_macd_diff(s: "pd.Series", w: int) -> "pd.Series":
        """MACD 一阶差分 (导数): macd_diff(col, N) = ts_delta(macd(col, N), 1)

        MACD 直方图的变化率. 正值表示动量加速, 负值表示减速.
        """
        macd_vals = ExpressionParser._calc_macd(s, w)
        return macd_vals - macd_vals.shift(1)

    @staticmethod
    def _calc_atr(df: "pd.DataFrame", w: int) -> "pd.Series":
        high = df.get('high', df['close'])
        low = df.get('low', df['close'])
        close_prev = df['close'].shift(1)
        tr = pd.concat([
            high - low,
            (high - close_prev).abs(),
            (low - close_prev).abs(),
        ], axis=1).max(axis=1)
        return tr.rolling(w, min_periods=1).mean()

    @staticmethod
    def _calc_weighted_ts_corr(s1: "pd.Series", s2: "pd.Series", w: int) -> "pd.Series":
        """Weighted Pearson correlation with linear decay weights within rolling window of size w.
        
        More recent observations receive higher weight, following the same scheme as decay_linear.
        Returns a Series of the same length as s1/s2, with NaN for windows < 2.
        """
        weights = np.arange(1, w + 1, dtype=float)

        def _wcorr(x, y):
            n = len(x)
            if n < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
                return np.nan
            ww = weights[-n:]
            ww = ww / ww.sum()
            mx = np.average(x, weights=ww)
            my = np.average(y, weights=ww)
            cov = np.average((x - mx) * (y - my), weights=ww)
            vx = np.average((x - mx) ** 2, weights=ww)
            vy = np.average((y - my) ** 2, weights=ww)
            prod = vx * vy
            denom = np.sqrt(prod) if prod > 0.0 else 0.0
            return cov / denom if denom > 1e-10 else 0.0

        result = np.full(len(s1), np.nan)
        for i in range(len(s1)):
            start = max(0, i - w + 1)
            end = i + 1
            result[i] = _wcorr(s1.values[start:end], s2.values[start:end])

        return pd.Series(result, index=s1.index)

    # Supported time-series functions (column, window -> Series)
    # When the DataFrame has a 'stock_code' column, these automatically
    # apply per-stock via groupby to avoid mixing different stocks' data.
    _TS_OPS = {
        'ts_mean': lambda s, w: s.rolling(w, min_periods=1).mean(),
        'ts_std': lambda s, w: s.rolling(w, min_periods=1).std(),
        'ts_max': lambda s, w: s.rolling(w, min_periods=1).max(),
        'ts_min': lambda s, w: s.rolling(w, min_periods=1).min(),
        'ts_sum': lambda s, w: s.rolling(w, min_periods=1).sum(),
        'ts_shift': lambda s, w: s.shift(w),
        'ts_delta': lambda s, w: s - s.shift(w),
        'ts_rank': lambda s, w: s.rolling(w, min_periods=1).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False),
        'ts_argmax': lambda s, w: s.rolling(w, min_periods=1).apply(
            lambda x: float(np.nanargmax(x)) if np.any(~np.isnan(x)) else np.nan, raw=True
        ),
        'ts_argmin': lambda s, w: s.rolling(w, min_periods=1).apply(
            lambda x: float(np.nanargmin(x)) if np.any(~np.isnan(x)) else np.nan, raw=True
        ),
        'decay_linear': lambda s, w: s.rolling(w, min_periods=1).apply(
            lambda x: np.dot(x, np.arange(1, len(x) + 1)) / np.sum(np.arange(1, len(x) + 1)) if len(x) > 0 else np.nan,
            raw=True
        ),
        'product': lambda s, w: s.rolling(w, min_periods=1).apply(lambda x: np.prod(x), raw=True),
        'ts_av_diff': lambda s, w: s - s.rolling(w, min_periods=1).mean(),
        'ts_zscore': lambda s, w: (s - s.rolling(w, min_periods=1).mean()) / (s.rolling(w, min_periods=1).std() + 1e-10),
        # Technical indicators
        'ema': lambda s, w: s.ewm(span=w, adjust=False).mean(),
        'sma': lambda s, w: s.rolling(w, min_periods=1).mean(),  # same as ts_mean
        'rsi': lambda s, w: ExpressionParser._calc_rsi(s, w),
        'macd': lambda s, w: ExpressionParser._calc_macd(s, w),
        'macd_diff': lambda s, w: ExpressionParser._calc_macd_diff(s, w),
        'wma': lambda s, w: s.rolling(w, min_periods=1).apply(
            lambda x: np.dot(x, np.arange(1, len(x) + 1)) / np.sum(np.arange(1, len(x) + 1)) if len(x) > 0 else np.nan,
            raw=True
        ),  # weighted moving average (same as decay_linear)
        # Higher-moment statistics (keys MUST be lowercase — func names are normalised)
        'skew': lambda s, w: s.rolling(w, min_periods=max(3, w // 2)).skew(),
        'kurt': lambda s, w: s.rolling(w, min_periods=max(3, w // 2)).kurt(),
        'vari': lambda s, w: s.rolling(w, min_periods=1).var(),
        'med': lambda s, w: s.rolling(w, min_periods=1).median(),
        'autocorr': lambda s, w: s.rolling(w, min_periods=max(3, w // 2)).apply(
            lambda x: x.autocorr() if len(x) >= 3 else np.nan, raw=False
        ),
        'quantile': lambda s, w, q: s.rolling(w, min_periods=1).quantile(q),
    }

    @staticmethod
    def _apply_ts_op_per_stock(df, inner_fn, op, window):
        """Apply a time-series operation per-stock when DataFrame has stock_code."""
        s = inner_fn(df)
        if 'stock_code' in df.columns:
            return s.groupby(df['stock_code']).transform(lambda x: op(x, window))
        return op(s, window)

    # Supported dual-column time-series functions (col1, col2, window -> Series)
    _TS_DUAL_OPS = {
        'ts_corr': lambda s1, s2, w: s1.rolling(w, min_periods=1).corr(s2),
        'ts_cov': lambda s1, s2, w: s1.rolling(w, min_periods=1).cov(s2),
        'vpd': lambda s1, s2, w: (
            (np.sign(s1.diff()) - np.sign(s2.diff())).rolling(w, min_periods=1).mean()
        ),
        'weighted_ts_corr': lambda s1, s2, w: ExpressionParser._calc_weighted_ts_corr(s1, s2, w),
    }

    # 2-argument dual-column operators (no window). Per-stock logic is
    # handled in ``_build_function`` (see ``_DUAL_OPS_2ARG_NO_WINDOW``
    # below) using a manual groupby to avoid the ``groupby.apply`` →
    # DataFrame wrapping pitfall.
    @staticmethod
    def _calc_obv(s1: "pd.Series", s2: "pd.Series") -> "pd.Series":
        """Cumulative On-Balance Volume: per-element ``sign(Δprice) × volume`` then cumsum.

        The caller is responsible for partitioning by stock_code BEFORE this
        is invoked (i.e. this is the no-groupby variant).
        """
        signed = (np.sign(s1.astype(float).diff()) * s2.astype(float)).fillna(0.0)
        return signed.cumsum()

    _DUAL_OPS_2ARG = {
        # Placeholder; the actual function in ``_build_function`` does the
        # per-stock split via groupby.cumsum to dodge the groupby.apply
        # → DataFrame wrapping issue.
        'obv': _calc_obv.__func__,
    }

    # Supported binary operations (base, exponent -> Series)
    _BINARY_OPS = {
        'power': lambda s, exp: s ** exp,
        'pow': lambda s, exp: s ** exp,  # alias
        'sign_power': lambda s, exp: np.sign(s) * (np.abs(s) ** exp),
        'max': lambda a, b: np.maximum(a, b),
        'min': lambda a, b: np.minimum(a, b),
        'div': lambda a, b: a / b.replace(0, np.nan),
        'add': lambda a, b: a + b,
        'sub': lambda a, b: a - b,
        'mul': lambda a, b: a * b,
    }

    # Industry neutralization (placeholder - requires industry data)
    _NEUTRALIZE_OPS = {
        'indneutralize': lambda s, industry: s - s.groupby(industry).transform('mean'),  # simple demeaning
        # v4.x: alias requested by the GA prompt, semantically equivalent for our purposes
        'argindneutralize': lambda s, industry: s - s.groupby(industry).transform('mean'),
    }

    # v4.x: union of every operator name the parser can resolve. Used by
    # _build_function to strip a single spurious 'ts_' prefix that the LLM
    # occasionally adds (e.g. 'ts_wma' -> 'wma', 'ts_vari' -> 'vari').
    _ALL_KNOWN_OP_NAMES = (
        set(_OPERATOR_ALIASES.values())
        | set(_CROSS_SECTIONAL_OPS)
        | set(_UNARY_OPS)
        | set(_TS_OPS)
        | set(_TS_DUAL_OPS)
        | set(_DUAL_OPS_2ARG)
        | set(_BINARY_OPS)
        | set(_NEUTRALIZE_OPS)
        | {"trade_when", "group_rank", "group_zscore", "pool_rank", "industry_zscore", "atr", "boll_upper", "boll_lower", "boll_mid", "clip", "where"}
    )

    def parse(self, expression: str, _depth: int = 0) -> Callable[[pd.DataFrame], pd.Series]:
        """Parse an expression string and return a callable.

        Args:
            expression: Factor expression, e.g. "rank(close/open)",
                        "ts_mean(volume, 20)"

        Returns:
            A callable that takes a DataFrame and returns a Series.
        """
        if _depth > self.MAX_DEPTH:
            raise ValueError(f"Expression nesting too deep (max {self.MAX_DEPTH})")

        expression = expression.strip()

        if len(expression) > self.MAX_EXPRESSION_LENGTH:
            raise ValueError(f"Expression too long (max {self.MAX_EXPRESSION_LENGTH} chars)")

        # Store depth for sub-calls
        self._depth = _depth

        # WQ mode: check unit-incompatible patterns at top level
        if self.mode == "wq" and _depth == 0:
            normalized = re.sub(r'\s+', ' ', expression.lower())
            for pattern, message in _WQ_UNIT_PATTERNS:
                if pattern.search(normalized):
                    raise ValueError(message)

        # Preprocess: convert C-style ternary operators to Python style
        if _depth == 0:
            expression = self._convert_ternary_operators(expression)

        logger.debug(f"Parsing expression: {expression}")

        # Try to match a function call at the outermost level.
        func_match = self._match_function_call(expression)
        if func_match is not None:
            func_name, args_str, remainder = func_match
            if not remainder:
                return self._build_function(func_name, args_str)

        # Otherwise treat as arithmetic column expression
        return self._build_arithmetic(expression)

    @staticmethod
    def _match_function_call(expression: str) -> tuple | None:
        """Match a function call at the start of expression.

        Returns (func_name, args_str, remainder) or None.
        remainder is the part after the closing paren (stripped).
        """
        m = re.match(r'^(\w+)\(', expression)
        if not m:
            return None

        func_name = m.group(1).lower()
        start = m.end() - 1  # index of '('
        depth = 0
        for i in range(start, len(expression)):
            if expression[i] == '(':
                depth += 1
            elif expression[i] == ')':
                depth -= 1
                if depth == 0:
                    args_str = expression[start + 1:i]
                    remainder = expression[i + 1:].strip()
                    return (func_name, args_str, remainder)
        return None

    def _sub_parse(self, expr: str) -> Callable[[pd.DataFrame], pd.Series]:
        """Parse a sub-expression, incrementing depth."""
        return self.parse(expr, self._depth + 1)

    def _validate_window(self, window: int, func_name: str) -> int:
        """Validate rolling window size (forbidding negative shift when strict_causal=True)."""
        if func_name == 'ts_shift' and self.strict_causal and window < 0:
            raise ValueError(
                f"{func_name}: negative shift ({window}) is lookahead and forbidden when strict_causal=True"
            )
        if func_name != 'ts_shift' and window < 1:
            raise ValueError(f"{func_name}: window must be >= 1, got {window}")
        if abs(window) > self.MAX_WINDOW:
            raise ValueError(f"{func_name}: |window| too large (max {self.MAX_WINDOW}), got {window}")
        return window

    def _build_function(
        self, func_name: str, args_str: str
    ) -> Callable[[pd.DataFrame], pd.Series]:
        """Build a callable for a named function."""

        # Apply operator aliases (e.g., delta -> ts_delta, delay -> ts_shift)
        func_name = self._OPERATOR_ALIASES.get(func_name, func_name)

        if self.mode == "wq" and func_name not in _WQ_OPERATORS:
            if func_name in _LOCAL_ONLY_OPERATORS:
                hint = _WQ_REPLACEMENTS.get(func_name, "")
                hint_msg = f"，替代方案：{hint}" if hint else ""
                raise ValueError(f"WQ 模式下不支持算子 '{func_name}'{hint_msg}")
            logger.warning(f"WQ 模式：未知算子 '{func_name}'，将作为远程算子透传给 WQ BRAIN")
            parts = self._split_top_level(args_str)
            for p in parts:
                p_stripped = p.strip()
                if p_stripped and not p_stripped.replace('.', '', 1).lstrip('-').isdigit():
                    try:
                        self._sub_parse(p_stripped)
                    except ValueError:
                        pass
            def _wq_unknown_op_stub(df, _name=func_name):
                raise RuntimeError(f"算子 '{_name}' 仅支持 WQ BRAIN 远程执行，不可本地计算")
            return _wq_unknown_op_stub

        if func_name in _WQ_REMOTE_ONLY_OPS:
            if self.mode != "wq":
                raise ValueError(f"算子 '{func_name}' 仅在 WQ 模式下可用，不支持本地计算")
            min_args, max_args, usage = _WQ_REMOTE_ONLY_OPS[func_name]
            parts = self._split_top_level(args_str)
            if len(parts) < min_args:
                raise ValueError(f"{func_name} 至少需要 {min_args} 个参数: {usage}")
            if max_args is not None and len(parts) > max_args:
                raise ValueError(f"{func_name} 最多 {max_args} 个参数: {usage}")
            for p in parts:
                self._sub_parse(p.strip())
            def _wq_remote_stub(df, _name=func_name):
                raise RuntimeError(f"算子 '{_name}' 仅支持 WQ BRAIN 远程执行，不可本地计算")
            return _wq_remote_stub

        # Cross-sectional ops: rank(), zscore(), scale(), normalize() group by trade_date
        if func_name in self._CROSS_SECTIONAL_OPS:
            inner = self._sub_parse(args_str)
            if func_name == 'rank':
                def _cs_rank(df, _inner=inner):
                    s = _inner(df)
                    if 'trade_date' in df.columns:
                        return s.groupby(df['trade_date']).rank(pct=True)
                    return s.rank(pct=True)
                return _cs_rank
            elif func_name in ('scale', 'normalize'):
                def _cs_scale(df, _inner=inner):
                    s = _inner(df)
                    if 'trade_date' in df.columns:
                        g = s.groupby(df['trade_date'])
                        g_min = g.transform('min')
                        g_max = g.transform('max')
                        return (s - g_min) / (g_max - g_min + 1e-10)
                    return (s - s.min()) / (s.max() - s.min() + 1e-10)
                return _cs_scale
            else:  # zscore
                def _cs_zscore(df, _inner=inner):
                    s = _inner(df)
                    if 'trade_date' in df.columns:
                        g = s.groupby(df['trade_date'])
                        return (s - g.transform('mean')) / (g.transform('std') + 1e-10)
                    return (s - s.mean()) / (s.std() + 1e-10)
                return _cs_zscore

        if func_name in self._UNARY_OPS:
            inner = self._sub_parse(args_str)
            op = self._UNARY_OPS[func_name]
            return lambda df, _op=op, _inner=inner: _op(_inner(df))

        if func_name == "quantile":
            parts = self._split_top_level(args_str)
            if len(parts) != 3:
                raise ValueError(
                    "quantile requires exactly 3 arguments: (column, window, quantile)"
                )
            inner = self._sub_parse(parts[0].strip())
            try:
                window_str = parts[1].strip().replace("−", "-").replace("–", "-").replace("－", "-")
                window = int(window_str)
            except ValueError:
                raise ValueError(
                    f"quantile \u7684\u7a97\u53e3\u53c2\u6570\u5fc5\u987b\u662f\u6574\u6570\uff0c\u4e0d\u80fd\u662f\u8868\u8fbe\u5f0f\u3002\u6536\u5230: {parts[1].strip()!r}"
                )
            window = self._validate_window(window, func_name)
            try:
                q = float(parts[2].strip())
            except ValueError:
                raise ValueError(
                    f"quantile \u7684\u5206\u4f4d\u6570\u53c2\u6570\u5fc5\u987b\u662f\u6d6e\u70b9\u6570 (0-1)\u3002\u6536\u5230: {parts[2].strip()!r}"
                )
            if not (0.0 <= q <= 1.0):
                raise ValueError(f"quantile \u7684\u5206\u4f4d\u6570\u5fc5\u987b\u5728 0~1 \u4e4b\u95f4\uff0c\u6536\u5230 {q}")
            return lambda df, _inner=inner, _w=window, _q=q: ExpressionParser._apply_ts_op_per_stock(df, _inner, lambda s, w, _q=_q: s.rolling(w, min_periods=1).quantile(_q), _w)

        if func_name in self._TS_OPS:
            parts = self._split_top_level(args_str)
            if len(parts) != (1 if func_name == "industry_zscore" else 2):
                raise ValueError(
                    f"{func_name} requires exactly 2 arguments: (column, window)"
                )
            inner = self._sub_parse(parts[0].strip())
            try:
                window_str = parts[1].strip().replace('\u2212', '-').replace('\u2013', '-').replace('\uff0d', '-')
                window = int(window_str)
            except ValueError:
                raise ValueError(
                    f"{func_name} 的窗口参数必须是整数，不能是表达式。"
                    f"收到: {parts[1].strip()!r}"
                )
            window = self._validate_window(window, func_name)
            op = self._TS_OPS[func_name]
            return lambda df, _op=op, _inner=inner, _w=window: ExpressionParser._apply_ts_op_per_stock(df, _inner, _op, _w)

        if func_name in self._TS_DUAL_OPS:
            parts = self._split_top_level(args_str)
            if len(parts) != 3:
                raise ValueError(
                    f"{func_name} requires exactly 3 arguments: (column1, column2, window)"
                )
            inner1 = self._sub_parse(parts[0].strip())
            inner2 = self._sub_parse(parts[1].strip())
            try:
                window_str = parts[2].strip().replace('\u2212', '-').replace('\u2013', '-').replace('\uff0d', '-')
                window = int(window_str)
            except ValueError:
                raise ValueError(
                    f"{func_name} 的窗口参数必须是整数，不能是表达式。"
                    f"收到: {parts[2].strip()!r}"
                )
            window = self._validate_window(window, func_name)
            op = self._TS_DUAL_OPS[func_name]
            def _ts_dual(df, _op=op, _i1=inner1, _i2=inner2, _w=window):
                s1, s2 = _i1(df), _i2(df)
                if 'stock_code' in df.columns:
                    # Apply per-stock. ``groupby.apply`` wraps a Series result
                    # in a DataFrame when the function returns a same-length
                    # Series, which downstream code can't handle. Force a
                    # ``pd.Series`` with the original group's index so the
                    # apply returns a flat Series.
                    tmp = pd.DataFrame({'s1': s1, 's2': s2, 'sc': df['stock_code']}, index=df.index)
                    res = tmp.groupby('sc', group_keys=False).apply(
                        lambda g: pd.Series(
                            _op(g['s1'], g['s2'], _w).values,
                            index=g.index,
                        ),
                        include_groups=False
                    )
                    return res.reindex(df.index)
                return _op(s1, s2, _w)
            return _ts_dual

        if func_name in self._DUAL_OPS_2ARG:
            parts = self._split_top_level(args_str)
            if len(parts) != 2:
                raise ValueError(
                    f"{func_name} requires exactly 2 arguments: (column1, column2)"
                )
            inner1 = self._sub_parse(parts[0].strip())
            inner2 = self._sub_parse(parts[1].strip())
            op = self._DUAL_OPS_2ARG[func_name]
            def _dual_2arg(df, _op=op, _i1=inner1, _i2=inner2):
                s1, s2 = _i1(df), _i2(df)
                if 'stock_code' in df.columns:
                    # ``groupby.apply`` wraps a same-length Series return in a
                    # DataFrame, which downstream code can't handle. For
                    # OBV (cumsum) we compute the per-element signed volume
                    # and then use ``groupby.cumsum`` which preserves shape
                    # and index. The diff itself is also per-stock so the
                    # first row of each stock gets the no-predecessor
                    # NaN → 0 fill (instead of comparing across stocks).
                    if func_name == 'obv':
                        price_diff = s1.astype(float).groupby(df['stock_code']).diff()
                        signed = (np.sign(price_diff) * s2.astype(float)).fillna(0.0)
                        return signed.groupby(df['stock_code']).cumsum()
                    # Generic fallback
                    tmp = pd.DataFrame({'s1': s1, 's2': s2, 'sc': df['stock_code']}, index=df.index)
                    res = tmp.groupby('sc', group_keys=False).apply(
                        lambda g: pd.Series(_op(g['s1'], g['s2']).values, index=g.index),
                        include_groups=False
                    )
                    return res.reindex(df.index)
                return _op(s1, s2)
            return _dual_2arg

        if func_name in self._BINARY_OPS:
            parts = self._split_top_level(args_str)
            if len(parts) != 2:
                raise ValueError(
                    f"{func_name} requires exactly 2 arguments"
                )
            base_fn = self._sub_parse(parts[0].strip())
            exp_fn = self._sub_parse(parts[1].strip())
            op = self._BINARY_OPS[func_name]
            return lambda df, _op=op, _base=base_fn, _exp=exp_fn: _op(_base(df), _exp(df))

        if func_name == 'trade_when':
            parts = self._split_top_level(args_str)
            if len(parts) != 3:
                raise ValueError("trade_when requires 3 arguments: (condition, alpha, hold_value)")
            cond_fn = self._sub_parse(parts[0].strip())
            alpha_fn = self._sub_parse(parts[1].strip())
            # 修复: MCTS/LLM 经常把第 3 个参数写成表达式 (例如 sigmoid(...)) 而非字面量数字。
            # 之前直接 float() 抛 ValueError, evaluator 把整个公式打 ERROR 丢掉。
            # 现在友好降级到 0.0,让 evaluator 仍能跑 L0 看到真实信号。
            try:
                hold_val = float(parts[2].strip())
                _hold_val_substituted = False
            except ValueError:
                hold_val = 0.0
                _hold_val_substituted = True
                # BUG-AUDIT (2026-06-08, BUG-TRADE-WHEN-SILENT): the
                # previous implementation logged this fallback at
                # DEBUG level, which is suppressed by the default
                # ``logging.WARNING`` handler. Operators inspecting
                # production logs would never see the silent
                # substitution. Promote to WARNING so a misbehaving
                # LLM/MCTS agent that emits a non-literal 3rd arg
                # (e.g. ``sigmoid(...)``) is visible in the log.
                logger.warning(
                    f"[trade_when] 3rd arg 非数字字面量, 降级为 0.0: {parts[2].strip()[:60]}"
                )
            def _trade_when(df, _cond=cond_fn, _alpha=alpha_fn, _hold=hold_val):
                _c_raw = _cond(df)
                cond = _c_raw.notna() & _c_raw.fillna(0).astype(bool)
                alpha = _alpha(df)
                result = pd.Series(np.nan, index=df.index)
                if 'stock_code' in df.columns:
                    for _, grp in df.groupby('stock_code'):
                        idx = grp.index
                        c, a = cond.loc[idx], alpha.loc[idx]
                        vals = pd.Series(np.nan, index=idx)
                        prev = _hold
                        for i in idx:
                            if c.loc[i]:
                                prev = a.loc[i]
                            vals.loc[i] = prev
                        result.loc[idx] = vals
                else:
                    prev = _hold
                    for i in df.index:
                        if cond.loc[i]:
                            prev = alpha.loc[i]
                        result.loc[i] = prev
                return result
            return _trade_when

        if func_name in ('group_rank', 'group_zscore', 'pool_rank', 'industry_zscore'):
            parts = self._split_top_level(args_str)
            if len(parts) != (1 if func_name == "industry_zscore" else 2):
                raise ValueError("industry_zscore requires 1 argument: (column)" if func_name == "industry_zscore" else f"{func_name} requires 2 arguments: (expression, group_column)")
            inner = self._sub_parse(parts[0].strip())
            group_col = parts[1].strip().strip("'\"") if len(parts) > 1 else ""
            if func_name in ('group_rank', 'pool_rank'):
                def _group_rank(df, _inner=inner, _gc=group_col):
                    s = _inner(df)
                    if _gc not in df.columns:
                        if 'trade_date' in df.columns:
                            return s.groupby(df['trade_date']).rank(pct=True)
                        return s.rank(pct=True)
                    if 'trade_date' in df.columns:
                        return s.groupby([df['trade_date'], df[_gc]]).rank(pct=True)
                    return s.groupby(df[_gc]).rank(pct=True)
                return _group_rank
            elif func_name == 'industry_zscore':
                def _industry_zscore(df, _inner=inner):
                    from qsearch.core.constants import DEFAULT_INDUSTRY_COL
                    icol = DEFAULT_INDUSTRY_COL
                    s = _inner(df)
                    if icol not in df.columns:
                        if 'trade_date' in df.columns:
                            g = s.groupby(df['trade_date'])
                            return (s - g.transform('mean')) / (g.transform('std') + 1e-10)
                        return (s - s.mean()) / (s.std() + 1e-10)
                    if 'trade_date' in df.columns:
                        g = s.groupby([df['trade_date'], df[icol]])
                    else:
                        g = s.groupby(df[icol])
                    return (s - g.transform('mean')) / (g.transform('std') + 1e-10)
                return _industry_zscore
            else:
                def _group_zscore(df, _inner=inner, _gc=group_col):
                    s = _inner(df)
                    if _gc not in df.columns:
                        if 'trade_date' in df.columns:
                            g = s.groupby(df['trade_date'])
                            return (s - g.transform('mean')) / (g.transform('std') + 1e-10)
                        return (s - s.mean()) / (s.std() + 1e-10)
                    if 'trade_date' in df.columns:
                        g = s.groupby([df['trade_date'], df[_gc]])
                    else:
                        g = s.groupby(df[_gc])
                    return (s - g.transform('mean')) / (g.transform('std') + 1e-10)
                return _group_zscore

        if func_name in self._NEUTRALIZE_OPS:
            parts = self._split_top_level(args_str)
            if len(parts) != 2:
                raise ValueError(f"{func_name} requires 2 arguments: (expression, industry)")
            inner = self._sub_parse(parts[0].strip())
            industry_col = parts[1].strip().strip("'\"")
            if self.mode == "wq":
                def _wq_indneut_stub(df):
                    raise RuntimeError("indneutralize 仅支持 WQ BRAIN 远程执行")
                return _wq_indneut_stub
            def _indneutralize(df, _inner=inner, _ic=industry_col):
                s = _inner(df)
                if _ic not in df.columns:
                    if 'trade_date' in df.columns:
                        return s - s.groupby(df['trade_date']).transform('mean')
                    return s - s.mean()
                if 'trade_date' in df.columns:
                    g = df[_ic]
                    return s - s.groupby([df['trade_date'], g]).transform('mean')
                return s - s.groupby(df[_ic]).transform('mean')
            return _indneutralize

        # ATR needs high/low/close columns, not a single series
        if func_name == 'atr':
            parts = self._split_top_level(args_str)
            if len(parts) != 1:
                raise ValueError("atr requires exactly 1 argument: (window)")
            window = self._validate_window(int(parts[0].strip()), func_name)
            def _atr(df, _w=window):
                if 'stock_code' in df.columns:
                    res = df.groupby('stock_code', group_keys=False).apply(
                        lambda g: ExpressionParser._calc_atr(g, _w),
                        include_groups=False
                    )
                    return res.reindex(df.index)
                return ExpressionParser._calc_atr(df, _w)
            return _atr

        # BOLL bands: boll_upper(col, N) / boll_lower(col, N) / boll_mid(col, N)
        if func_name in ('boll_upper', 'boll_lower', 'boll_mid'):
            parts = self._split_top_level(args_str)
            if len(parts) != 2:
                raise ValueError(f"{func_name} requires exactly 2 arguments: (column, window)")
            inner = self._sub_parse(parts[0].strip())
            window = self._validate_window(int(parts[1].strip()), func_name)
            if func_name == 'boll_upper':
                def _boll_op(s, w):
                    return s.rolling(w, min_periods=1).mean() + 2 * s.rolling(w, min_periods=1).std()
            elif func_name == 'boll_lower':
                def _boll_op(s, w):
                    return s.rolling(w, min_periods=1).mean() - 2 * s.rolling(w, min_periods=1).std()
            else:  # boll_mid
                def _boll_op(s, w):
                    return s.rolling(w, min_periods=1).mean()
            return lambda df, _op=_boll_op, _i=inner, _w=window: ExpressionParser._apply_ts_op_per_stock(df, _i, _op, _w)

        if func_name == 'clip':
            parts = self._split_top_level(args_str)
            if len(parts) != 3:
                raise ValueError("clip requires exactly 3 arguments: (expr, lower, upper)")
            inner = self._sub_parse(parts[0].strip())
            lower_fn = self._sub_parse(parts[1].strip())
            upper_fn = self._sub_parse(parts[2].strip())
            return lambda df, _inner=inner, _lo=lower_fn, _hi=upper_fn: _inner(df).clip(lower=_lo(df), upper=_hi(df))

        if func_name == 'where':
            parts = self._split_top_level(args_str)
            if len(parts) != 3:
                raise ValueError("where requires exactly 3 arguments: (condition, true_value, false_value)")
            cond_fn = self._sub_parse(parts[0].strip())
            true_fn = self._sub_parse(parts[1].strip())
            false_fn = self._sub_parse(parts[2].strip())
            return lambda df, _c=cond_fn, _t=true_fn, _f=false_fn: (
                _t(df).where((_cv := _c(df)).notna() & _cv.fillna(0).astype(bool), _f(df))
            )

        # v3.6: Unknown function -> fallback to 'close' column
        # v4.x: before logging the unknown-function warning, tolerate a single
        # spurious 'ts_' prefix (LLM hallucination guard). Recursion reuses
        # the alias chain with the stripped name.
        if (
            func_name.startswith('ts_')
            and len(func_name) > 3
            and func_name[3:] in self._ALL_KNOWN_OP_NAMES
        ):
            return self._build_function(func_name[3:], args_str)

        raise ValueError(
            f"Unknown function '{func_name}'. "
            f"If this operator is needed, register it in _TS_OPS or an appropriate registry."
        )

    def _build_arithmetic(
        self, expression: str
    ) -> Callable[[pd.DataFrame], pd.Series]:
        """Build a callable for simple arithmetic on columns.

        Supports: col, col/col, col*col, col+col, col-col, col^col, and numeric literals.
        Also supports special variables: vwap, adv{N}, returns, cap.
        Also supports Python ternary operator: value_if_true if condition else value_if_false
        Also supports comparison operators: >, <, >=, <=, ==, !=
        """
        expression = expression.strip()

        # Check for Python ternary operator (if...else)
        # Pattern: value_if_true if condition else value_if_false
        if ' if ' in expression and ' else ' in expression:
            # Find the positions of 'if' and 'else' at the top level
            if_pos = self._find_keyword(expression, ' if ')
            else_pos = self._find_keyword(expression, ' else ')

            if if_pos is not None and else_pos is not None and if_pos < else_pos:
                true_val_expr = expression[:if_pos].strip()
                condition_expr = expression[if_pos + 4:else_pos].strip()
                false_val_expr = expression[else_pos + 6:].strip()

                true_val_fn = self._sub_parse(true_val_expr)
                condition_fn = self._sub_parse(condition_expr)
                false_val_fn = self._sub_parse(false_val_expr)

                return lambda df, _t=true_val_fn, _c=condition_fn, _f=false_val_fn: (
                    # BUG-AUDIT: cast condition to bool to match the
                    # semantics of the dedicated ``where`` /
                    # ``trade_when`` operators. A negative numeric
                    # condition (e.g. ``-volume``) would otherwise be
                    # treated as False here, breaking Python truthiness
                    # for ternary expressions.
                    _t(df).where((_cv := _c(df)).notna() & _cv.fillna(0).astype(bool), _f(df))
                )

        # Try logical operators (lowest precedence, evaluated first during parsing)
        for op_str, op_fn in [
            (' or ', lambda a, b: ((a.notna() & a.fillna(0).astype(bool)) | (b.notna() & b.fillna(0).astype(bool))).astype(float)),
            (' and ', lambda a, b: ((a.notna() & a.fillna(0).astype(bool)) & (b.notna() & b.fillna(0).astype(bool))).astype(float)),
        ]:
            idx = self._find_keyword(expression, op_str)
            if idx is not None:
                left = self._sub_parse(expression[:idx])
                right = self._sub_parse(expression[idx + len(op_str):])
                return lambda df, _l=left, _r=right, _op=op_fn: _op(_l(df), _r(df))

        # Try bitwise logical operators (& and |, same semantics as and/or for conditions)
        for op_str, op_fn in [
            ('|', lambda a, b: ((a.notna() & a.fillna(0).astype(bool)) | (b.notna() & b.fillna(0).astype(bool))).astype(float)),
            ('&', lambda a, b: ((a.notna() & a.fillna(0).astype(bool)) & (b.notna() & b.fillna(0).astype(bool))).astype(float)),
        ]:
            idx = self._find_operator(expression, op_str)
            if idx is not None:
                left = self._sub_parse(expression[:idx])
                right = self._sub_parse(expression[idx + len(op_str):])
                return lambda df, _l=left, _r=right, _op=op_fn: _op(_l(df), _r(df))

        # Try comparison operators
        for op_str, op_fn in [
            ('>=', lambda a, b: (a >= b).astype(float)),
            ('<=', lambda a, b: (a <= b).astype(float)),
            ('==', lambda a, b: (a == b).astype(float)),
            ('!=', lambda a, b: (a != b).astype(float)),
            ('>', lambda a, b: (a > b).astype(float)),
            ('<', lambda a, b: (a < b).astype(float)),
        ]:
            idx = self._find_operator(expression, op_str)
            if idx is not None:
                left = self._sub_parse(expression[:idx])
                right = self._sub_parse(expression[idx + len(op_str):])
                return lambda df, _l=left, _r=right, _op=op_fn: _op(_l(df), _r(df))

        # Try keyword arithmetic operators (div, add, sub, mul)
        for op_str, op_fn in [
            (' add ', lambda a, b: a + b),
            (' sub ', lambda a, b: a - b),
            (' div ', lambda a, b: a / b.replace(0, np.nan)),
            (' mul ', lambda a, b: a * b),
        ]:
            idx = self._find_keyword(expression, op_str)
            if idx is not None:
                left = self._sub_parse(expression[:idx])
                right = self._sub_parse(expression[idx + len(op_str):])
                return lambda df, _l=left, _r=right, _op=op_fn: _op(_l(df), _r(df))

        # Try binary operators grouped by precedence (lowest first).
        # For same-precedence operators (+, - and *, /), find the rightmost
        # top-level occurrence among ALL operators in the group to ensure
        # correct left-to-right associativity (BUG-ARITH-LEFT-ASSOC).
        # E.g. a + b - c → (a + b) - c, not a + (b - c).
        for op_group in [
            ('+', '-'),
            ('*', '/'),
            ('^',),
        ]:
            best_idx = None
            best_op_char = None
            for op_char in op_group:
                idx = self._find_operator(expression, op_char)
                if idx is not None and (best_idx is None or idx > best_idx):
                    best_idx = idx
                    best_op_char = op_char
            if best_idx is not None:
                left = self._sub_parse(expression[:best_idx])
                right = self._sub_parse(expression[best_idx + 1:])
                op_fn = {
                    '+': lambda a, b: a + b,
                    '-': lambda a, b: a - b,
                    '*': lambda a, b: a * b,
                    '/': lambda a, b: a / b.replace(0, np.nan),
                    '^': lambda a, b: a ** b,
                }[best_op_char]
                return lambda df, _l=left, _r=right, _op=op_fn: _op(_l(df), _r(df))

        # Unary negation: -expr  (treat as 0 - expr)
        if expression.startswith('-'):
            inner = self._sub_parse(expression[1:])
            return lambda df, _inner=inner: -_inner(df)

        # Strip outer parentheses
        if expression.startswith('(') and expression.endswith(')'):
            return self._sub_parse(expression[1:-1])

        # Numeric literal
        try:
            val = float(expression)
            return lambda df, _v=val: pd.Series(_v, index=df.index)
        except ValueError:
            pass

        # Special variables (vwap, returns, cap) — case-insensitive
        expr_lower = expression.lower()
        if expr_lower in self._SPECIAL_VARS:
            if self.mode == "wq" and expr_lower not in _WQ_SPECIAL_VARS:
                raise ValueError(f"WQ 模式下不支持变量 '{expr_lower}'")
            var_fn = self._SPECIAL_VARS[expr_lower]
            return lambda df, _fn=var_fn: _fn(df)

        # Average daily volume: adv{N} (e.g., adv20, adv60) — case-insensitive
        if expr_lower.startswith('adv') and expr_lower[3:].isdigit():
            window = self._validate_window(int(expr_lower[3:]), 'adv')
            return lambda df, _w=window: (
                df.groupby('stock_code')['volume'].transform(lambda x: x.rolling(_w, min_periods=1).mean())
                if 'stock_code' in df.columns
                else df['volume'].rolling(_w, min_periods=1).mean()
            )

        # Implicit multiplication: whitespace-separated tokens at top level
        # (no operators found). Handles LLM-generated formulas where an
        # operator is missing, e.g. "ts_max(close, 20) 5 close" which
        # should be parsed as "ts_max(close, 20) * 5 * close".
        if ' ' in expression:
            tokens = ExpressionParser._tokenize_whitespace(expression)
            if len(tokens) > 1:
                parsed = []
                for tok in tokens:
                    try:
                        parsed.append(self._sub_parse(tok))
                    except ValueError:
                        break
                if len(parsed) == len(tokens):
                    def _implicit_mul(df, _fns=parsed):
                        result = _fns[0](df)
                        for fn in _fns[1:]:
                            result = result * fn(df)
                        return result
                    return _implicit_mul

        # Column reference — only allow known columns (case-insensitive)
        col_name = expr_lower.strip()
        from qsearch.core.field_registry import ALL_FIELDS as _REGISTRY_ALL_FIELDS
        from qsearch.core.field_registry import FIELD_ALIAS_MAP as _FIELD_ALIAS_MAP
        from qsearch.core.field_registry import PRICE_FIELDS as _PRICE_FIELDS
        _PRICE_COLUMNS = _PRICE_FIELDS
        _ALLOWED_COLUMNS = _PRICE_FIELDS | _REGISTRY_ALL_FIELDS | self.extra_fields
        # Apply the registry alias map; anything not in the map is identity.
        col_name = _FIELD_ALIAS_MAP.get(col_name, col_name)

        if self.mode == "wq":
            if col_name in _LOCAL_ONLY_COLUMNS:
                hint = _WQ_REPLACEMENTS.get(col_name, "")
                hint_msg = f"，替代方案：{hint}" if hint else ""
                raise ValueError(f"WQ 模式下不支持列 '{col_name}'{hint_msg}")
            is_wq_news = any(col_name.startswith(p) for p in _WQ_NEWS_PREFIXES)
            is_wq_group = any(col_name.startswith(p) for p in _WQ_GROUP_PREFIXES)
            if col_name in _WQ_COLUMNS or col_name in _WQ_EXTENDED_FIELDS or is_wq_news or is_wq_group:
                def _wq_field_stub(df, _c=col_name):
                    if _c in df.columns:
                        return df[_c]
                    raise RuntimeError(f"WQ 字段 '{_c}' 无本地数据，请通过 WQ BRAIN 远程执行")
                return _wq_field_stub
            if col_name in _REGISTRY_ALL_FIELDS:
                pass  # fall through to local column
            else:
                logger.warning(f"WQ 模式：未知字段 '{col_name}'，将透传给 WQ BRAIN 校验")
                def _wq_unknown_field_stub(df, _c=col_name):
                    if _c in df.columns:
                        return df[_c]
                    raise RuntimeError(f"WQ 字段 '{_c}' 无本地数据，请通过 WQ BRAIN 远程执行")
                return _wq_unknown_field_stub

        if col_name not in _ALLOWED_COLUMNS:
            raise ValueError(f"Unknown column or variable: {col_name!r}")
        return lambda df, _c=col_name: df[_c]

    @staticmethod
    def _find_keyword(expr: str, keyword: str) -> int | None:
        """Find the rightmost top-level occurrence of a keyword (e.g., ' if ', ' else ')."""
        depth = 0
        result = None
        keyword_len = len(keyword)

        for i in range(len(expr) - keyword_len + 1):
            ch = expr[i]
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
            elif depth == 0 and expr[i:i+keyword_len] == keyword:
                result = i

        return result

    @staticmethod
    def _find_operator(expr: str, op: str) -> int | None:
        """Find the rightmost top-level occurrence of an operator."""
        depth = 0
        result = None
        op_len = len(op)
        i = 0
        while i < len(expr):
            ch = expr[i]
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
            elif depth == 0 and i > 0 and expr[i:i + op_len] == op:
                if op_len == 1 and ch in '<>=!':
                    # Single-char op: skip if it's part of a two-char operator
                    next_ch = expr[i + 1] if i + 1 < len(expr) else ''
                    prev_ch = expr[i - 1] if i > 0 else ''
                    if next_ch == '=' or (ch == '=' and prev_ch in '<>!='):
                        i += 1
                        continue
                # Unary minus guard: '-' preceded by an operator is unary, not binary
                if op == '-':
                    preceding = expr[:i].rstrip()
                    if preceding and preceding[-1] in '+-*/(,^:':
                        i += 1
                        continue
                result = i
            i += 1
        return result

    @staticmethod
    def _split_top_level(s: str) -> list:
        """Split a string by commas at the top level (outside parentheses)."""
        parts = []
        depth = 0
        current = []
        for ch in s:
            if ch == '(':
                depth += 1
                current.append(ch)
            elif ch == ')':
                depth -= 1
                current.append(ch)
            elif ch == ',' and depth == 0:
                parts.append(''.join(current))
                current = []
            else:
                current.append(ch)
        if current:
            parts.append(''.join(current))
        return parts

    @staticmethod
    def _tokenize_whitespace(expr: str) -> list:
        """Split expression by whitespace while respecting parentheses.

        Returns tokens in the order they appear. Each token is a substring
        delimited by whitespace at the top level. Parenthesized groups are
        treated as part of their enclosing token, so spaces inside function
        calls (e.g. "ts_max(close, 20)") do not split the token.

        Example: "ts_max(close, 20) 5 close" → ["ts_max(close, 20)", "5", "close"]
        """
        tokens = []
        i = 0
        while i < len(expr):
            if expr[i].isspace():
                i += 1
                continue
            # Build a token that may contain parenthesized subexpressions.
            # Parenthesized groups are skipped as a unit so internal spaces
            # (e.g. after a comma) don't split the token.
            j = i
            while j < len(expr):
                if expr[j].isspace():
                    break
                if expr[j] == '(':
                    # Skip over the parenthesized group as a unit
                    depth = 1
                    j += 1
                    while j < len(expr) and depth > 0:
                        if expr[j] == '(':
                            depth += 1
                        elif expr[j] == ')':
                            depth -= 1
                        j += 1
                else:
                    j += 1
            tokens.append(expr[i:j])
            i = j
        return tokens

    @staticmethod
    def _convert_ternary_operators(expression: str) -> str:
        """Convert C-style ternary operators to Python style.

        Converts: (condition) ? true_value : false_value
        To:       (true_value if condition else false_value)

        Uses a parenthesis-aware scanner instead of a fragile regex,
        correctly handling nested parens in any branch (BUG-TERNARY-REGEX).

        Args:
            expression: Expression that may contain C-style ternary operators

        Returns:
            Expression with Python-style ternary operators

        Examples:
            >>> ExpressionParser._convert_ternary_operators("((x > 0) ? a : b)")
            '((a if x > 0 else b))'
            >>> ExpressionParser._convert_ternary_operators("rank(ts_argmax(sign_power(((returns < 0) ? ts_std(returns, 20) : close), 2), 5))")
            'rank(ts_argmax(sign_power(((ts_std(returns, 20) if returns < 0 else close)), 2), 5))'
        """
        max_iterations = 20
        iteration = 0

        while '?' in expression and iteration < max_iterations:
            iteration += 1
            old_expression = expression

            # Find the '?' at the deepest nesting level (innermost ternary)
            # Track depth per character; pick the last '?' at max depth
            q_pos = -1
            q_depth = -1
            depth = 0
            for i, ch in enumerate(expression):
                if ch == '(':
                    depth += 1
                elif ch == ')':
                    depth -= 1
                elif ch == '?' and depth > q_depth:
                    q_pos = i
                    q_depth = depth

            if q_pos == -1:
                break

            # The ternary is wrapped in outer parens: ( ... ? ... : ... )
            # The outer '(' is where depth went from 0 to 1 in the forward scan,
            # but since we're at depth q_depth, the outer wrapper for THIS ternary
            # is at depth q_depth - 1.
            #
            # Walk back from '?' to find the '(' that opens this ternary.
            # The condition sits between this '(' and the ')' right before '?'.
            depth = q_depth  # current depth at '?' position
            outer_open = -1
            for i in range(q_pos - 1, -1, -1):
                ch = expression[i]
                if ch == ')':
                    depth += 1
                elif ch == '(':
                    depth -= 1
                    if depth == q_depth - 1:
                        outer_open = i
                        break
            if outer_open == -1:
                break

            # Find the matching ')' for outer_open — this is the closing of the ternary
            depth = q_depth - 1  # depth at outer_open
            outer_close = -1
            for i in range(outer_open + 1, len(expression)):
                ch = expression[i]
                if ch == '(':
                    depth += 1
                elif ch == ')':
                    depth -= 1
                    if depth == q_depth - 2:  # back to depth before outer_open
                        outer_close = i
                        break
            if outer_close == -1:
                break

            # The condition is between the last ')' before '?' at depth q_depth
            # and its matching '('
            # Find the ')' right before '?' at depth q_depth
            cond_close = -1
            depth = q_depth
            for i in range(q_pos - 1, -1, -1):
                ch = expression[i]
                if ch == ')':
                    depth += 1
                    if depth == q_depth + 1:
                        cond_close = i
                        break
                elif ch == '(':
                    depth -= 1
            if cond_close == -1:
                # Condition is not wrapped in parens (unusual but possible)
                # Treat everything between outer_open+1 and q_pos as condition
                condition = expression[outer_open + 1:q_pos].strip()
            else:
                # Find matching '(' for cond_close
                depth = q_depth + 1  # depth at cond_close
                cond_open = -1
                for i in range(cond_close - 1, -1, -1):
                    ch = expression[i]
                    if ch == ')':
                        depth += 1
                    elif ch == '(':
                        depth -= 1
                        if depth == q_depth:
                            cond_open = i
                            break
                if cond_open == -1:
                    condition = expression[outer_open + 1:q_pos].strip()
                else:
                    condition = expression[cond_open + 1:cond_close].strip()

            # Find ':' at depth q_depth after '?'
            colon_pos = -1
            depth = q_depth
            for i in range(q_pos + 1, len(expression)):
                ch = expression[i]
                if ch == '(':
                    depth += 1
                elif ch == ')':
                    depth -= 1
                    if depth < q_depth:  # past the closing paren
                        break
                elif ch == ':' and depth == q_depth:
                    colon_pos = i
                    break
            if colon_pos == -1:
                break

            true_val = expression[q_pos + 1:colon_pos].strip()
            false_val = expression[colon_pos + 1:outer_close].strip()

            # Reconstruct: replace the inner content of the ternary
            # (between outer parens) with Python-style equivalent.
            # The outer parens stay as structural delimiters.
            replacement = f"({true_val} if {condition} else {false_val})"
            expression = expression[:outer_open + 1] + replacement + expression[outer_close:]

            if expression == old_expression:
                break

        return expression


def parse_expression(
    expression: str,
    mode: str = "local",
    *,
    strict_causal: bool = True,
    extra_fields: object | None = None,
) -> Callable[[pd.DataFrame], pd.Series]:
    """Convenience function to parse a factor expression.

    Args:
        expression: e.g. "rank(close/open)", "ts_mean(volume, 20)"
        mode: "local" (all operators) or "wq" (WQ BRAIN compatible only)
        strict_causal: if True, forbid negative ts_shift/delay lookahead at parse time
        extra_fields: optional per-run staging column names (never mutates global SSOT)

    Returns:
        Callable that takes a DataFrame and returns factor values as a Series.
    """
    parser = ExpressionParser(mode=mode, strict_causal=strict_causal, extra_fields=extra_fields)
    return parser.parse(expression)


_ALIAS_NORMALIZE = {
    'delta': 'ts_delta', 'delay': 'ts_shift', 'stddev': 'ts_std',
    'ts_stddev': 'ts_std', 'ts_std_dev': 'ts_std',
    'covariance': 'ts_cov', 'correlation': 'ts_corr',
    'ts_decay_linear': 'decay_linear', 'ts_product': 'product',
    'ts_delay': 'ts_shift', 'ts_covariance': 'ts_cov',
    'ts_arg_max': 'ts_argmax', 'ts_arg_min': 'ts_argmin',
    'indneutralize': 'indneutralize', 'IndNeutralize': 'indneutralize',
}


def normalize_expression(expression: str) -> str:
    """Canonicalize an expression for similarity comparison."""
    expr = re.sub(r'\s+', '', expression.lower())
    for alias, canonical in _ALIAS_NORMALIZE.items():
        expr = re.sub(rf'\b{re.escape(alias)}\b', canonical, expr)
    return expr


_OP_PATTERN = re.compile(r'([a-z_][a-z0-9_]*)\s*\(')
_FIELD_PATTERN = re.compile(r'\b([a-z_][a-z0-9_]*)\b')
# BUG-AUDIT (R8): strict numeric-literal regex — covers integers,
# decimals, and scientific notation. Used by ``extract_components``
# to drop numeric tokens (window arguments, etc.) from the field set.
_NUMERIC_LITERAL_RE = re.compile(r'^-?\d+(\.\d+)?([eE][-+]?\d+)?$')

# BUG-AUDIT (R11): infix binary operator map. ``extract_components`` and
# the downstream ``extract_operator_family`` previously only detected
# function-call operators (e.g. ``ts_mean(close, 10)``), missing the
# infix arithmetic form (``close - open``). This caused the family
# classifier to silently return ``[]`` for plain-arithmetic expressions
# and let the family-level failure counter ignore them entirely.
_INFIX_OP_MAP = {
    "+": "add",
    "-": "sub",
    "*": "mul",
    "/": "div",
    "^": "power",
}
# Detect infix ops while ignoring unary negation (a leading ``-`` or a
# ``-`` after an opening paren / another operator). The lookbehind
# requires a value-end char (ident char or close paren) at the position
# just before the optional whitespace before the op, so unary negation
# at the start of an expression (``-close``) and after ``(``/``[``/
# comma/operator is excluded. The lookahead requires a value-start char
# (ident char or open paren) on the other side, so a trailing
# operator (``a +``) is not matched either.
_INFIX_OP_RE = re.compile(
    r"(?<=[A-Za-z0-9_\)])"     # value-end before the op (after optional ws)
    r"\s*"
    r"(?P<op>[+\-*/^])"        # the four binary ops + binary sub
    r"(?=\s*[A-Za-z_0-9\(])"   # value-start after the op (allowing ws)
)


def extract_components(expression: str) -> dict:
    """Extract operator names and field names from an expression.

    BUG-AUDIT (R8): previous version had a dead ``and False`` in the
    numeric filter, so the surrounding ``try/except`` never ran. The
    filter effectively relied on the next line
    ``w.replace('.', '').isdigit()`` only, which still mis-classified
    things like ``"1.5e2"`` (scientific notation) as a field rather
    than dropping them. Use a strict numeric regex so all numeric
    literals are filtered out in one place.

    BUG-AUDIT (R11): infix binary operators (``+ - * / ^``) are now
    detected via ``_INFIX_OP_RE`` and added to the operators set using
    the ``_INFIX_OP_MAP`` mapping. Unary negation (``-close``) is
    excluded by the leading-context guard.
    """
    expr_lower = expression.lower()
    operators = set(_OP_PATTERN.findall(expr_lower))
    # R11: pick up infix arithmetic operators (close - open, close + open, etc.)
    for m in _INFIX_OP_RE.finditer(expr_lower):
        op_name = _INFIX_OP_MAP.get(m.group("op"))
        if op_name:
            operators.add(op_name)
    all_words = set(_FIELD_PATTERN.findall(expr_lower))
    all_ops = _WQ_OPERATORS | _LOCAL_ONLY_OPERATORS | {'if', 'else', 'and', 'or'}
    fields = all_words - operators - all_ops - {'true', 'false'}
    fields = {w for w in fields if not _NUMERIC_LITERAL_RE.match(w)}
    return {"operators": operators, "fields": fields}


# ─────────────────────────────────────────────────────────────
# Expression syntax pre-validator — lightweight checks that catch
# common issues before they reach the Rust bridge (or evaluator).
# ─────────────────────────────────────────────────────────────

# Functions known to accept exactly 1 argument.
# Calling them with top-level commas (e.g. ``rank(volume,10)``) is
# always a syntax error — the Rust engine rejects them, and the
# Python evaluator silently ignores the extra argument.
_SINGLE_ARG_FUNCS = frozenset({
    'rank', 'zscore',
    'log', 'abs', 'sign', 'scale', 'tanh', 'sigmoid', 'exp', 'sqrt',
    'negate',
})

# Set of all known operator/function names recognised by the parser.
_KNOWN_FUNC_NAMES: frozenset[str] = frozenset(
    ExpressionParser._ALL_KNOWN_OP_NAMES
    | ExpressionParser._OPERATOR_ALIASES.keys()
    | {'ts_corr', 'ts_cov', 'vpd', 'obv'}
    | {'indneutralize', 'argindneutralize'}
)

# Common market-data column names — not function calls.
_KNOWN_DATA_COLUMNS: frozenset[str] = frozenset({
    'open', 'high', 'low', 'close', 'volume', 'amount', 'vwap',
    'returns', 'market_cap', 'circ_mv', 'total_mv', 'shares',
    'bps', 'revenue', 'pe_ttm', 'pb', 'roe', 'adv20', 'adv5',
    'industry', 'sector',
})


def _split_top_level(s: str, sep: str = ',') -> list[str]:
    """Split ``s`` by ``sep`` at the top nesting level only.
    
    Used internally by :func:`validate_expression_syntax`.
    """
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for c in s:
        if c == '(':
            depth += 1
            current.append(c)
        elif c == ')':
            depth -= 1
            current.append(c)
        elif c == sep and depth == 0:
            parts.append(''.join(current).strip())
            current = []
        else:
            current.append(c)
    parts.append(''.join(current).strip())
    return [p for p in parts if p]


def validate_expression_syntax(expr: str) -> tuple[bool, str]:
    """Quick syntax validation for a factor expression.

    Checks performed (in order):
      1. Empty expression.
      2. Parenthesis balance (every ``(`` has a matching ``)``).
      3. Nesting depth ≤ 30.
      4. Known single-argument functions are not called with multiple
         top-level arguments (e.g. ``rank(volume,10)`` → error).

    Returns
    -------
    (True, "") or (False, "reason string").
    """
    if not expr or not expr.strip():
        return False, "Empty expression"

    expr_str = expr.strip()

    # 1. Parenthesis balance
    depth = 0
    for i, ch in enumerate(expr_str):
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        if depth < 0:
            return False, f"Unbalanced parentheses: unexpected ')' at position {i}"
    if depth > 0:
        return False, f"Unbalanced parentheses: missing {depth} closing ')'"

    # 2. Nesting depth
    max_depth = 0
    depth = 0
    for ch in expr_str:
        if ch == '(':
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == ')':
            depth -= 1
    if max_depth > 30:
        return False, f"Nesting depth {max_depth} exceeds limit (30)"

    # 3. Known single-argument functions with too many arguments
    _FUNC_CALL_RE = re.compile(r'(\w+)\s*\(')
    pos = 0
    while pos < len(expr_str):
        m = _FUNC_CALL_RE.search(expr_str, pos)
        if not m:
            break
        func_name = m.group(1).lower()

        # Find matching closing paren
        paren_depth = 1
        i = m.end()
        while i < len(expr_str) and paren_depth > 0:
            if expr_str[i] == '(':
                paren_depth += 1
            elif expr_str[i] == ')':
                paren_depth -= 1
            i += 1
        if paren_depth != 0:
            return False, f"Unbalanced parentheses in call to '{func_name}'"

        args_str = expr_str[m.end():i - 1]

        if func_name in _SINGLE_ARG_FUNCS:
            args = _split_top_level(args_str, ',')
            if len(args) > 1:
                return False, (
                    f"Function '{func_name}' takes 1 argument, "
                    f"got {len(args)}: {expr_str[:80]}"
                )

        pos = m.end()

    return True, ""


def compute_factor_values(
    expression: str, df: pd.DataFrame, mode: str = "local"
) -> pd.Series | None:
    """Parse an expression and compute factor values for a DataFrame.

    Convenience wrapper around ``parse_expression`` that handles errors
    and returns a Series aligned to ``df.index``.
    """
    try:
        func = parse_expression(expression, mode=mode)
        result = func(df)
        if isinstance(result, pd.Series):
            return result
        return pd.Series(result, index=df.index) if result is not None else None
    except Exception:
        return None
