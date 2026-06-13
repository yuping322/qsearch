"""Unified market regime detection — single source of truth.

Data sources (index-only, no stock-level data needed for most dims):
  - data/index/sh000300.parquet  (HS300, large cap benchmark)
  - data/index/sh000905.parquet  (CSI500, mid cap)
  - data/index/sh000852.parquet  (CSI1000, small cap)
  - data/benchmark/benchmark_*.parquet (cached returns)

Usage:
    from qsearch.core.regime import detect_regime, RegimeCondition, match_regime

    # Today's regime
    regime = detect_regime()
    print(regime.trend, regime.volatility, regime.size)

    # Regime for a specific date
    regime = detect_regime(date="2024-01-15")

    # Check if a factor's declared condition matches today
    if match_regime(today, factor.declared_regime):
        activate(factor)
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.stats import spearmanr
    HAS_SCIPY = True
except ImportError:
    spearmanr = None
    HAS_SCIPY = False

logger = logging.getLogger(__name__)

# Trend strength thresholds on the [-1, 1] trend score (post-tanh).
TREND_STRONG_BULL = 0.6
TREND_BULL = 0.2
TREND_WEAK_BEAR = -0.2
TREND_BEAR = -0.6

# Style thresholds on the [-1, 1] style score.
STYLE_MOMENTUM = 0.2
STYLE_REVERSAL = -0.2

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DATA_DIR = _PROJECT_ROOT / "data"
_INDEX_DIR = _DATA_DIR / "index"
_BENCHMARK_DIR = _DATA_DIR / "benchmark"


# ─── RegimeCondition — 标准 regime 表示 ──────────────────────────────────────


@dataclass
class RegimeCondition:
    """因子自声明的适用条件. 空字符串 = 该维度不限制 (partial match).

    离散值用于直观理解和因子声明，连续值 (.raw) 用于聚类和数值匹配.
    """
    trend: str = ""         # strong_bull | bull | weak_bull | mixed | weak_bear | bear | strong_bear
    volatility: str = ""    # high | moderate | low
    size: str = ""          # small | large | balanced
    style: str = ""         # momentum | reversal | balanced
    liquidity: str = ""     # high | normal | low
    dispersion: str = ""    # high | normal | low

    # 连续值 (-1..+1 for symmetric dims, 0..1 for bounded dims)
    trend_raw: float = 0.0
    vol_raw: float = 0.5
    size_raw: float = 0.0
    style_raw: float = 0.0
    liq_raw: float = 0.5
    disp_raw: float = 0.5

    def to_vector(self) -> np.ndarray:
        return np.array([
            self.trend_raw, self.vol_raw, self.size_raw,
            self.style_raw, self.liq_raw, self.disp_raw,
        ])

    def to_dict(self) -> dict:
        return {
            "trend": self.trend, "volatility": self.volatility,
            "size": self.size, "style": self.style,
            "liquidity": self.liquidity, "dispersion": self.dispersion,
            "trend_raw": self.trend_raw, "vol_raw": self.vol_raw,
            "size_raw": self.size_raw, "style_raw": self.style_raw,
            "liq_raw": self.liq_raw, "disp_raw": self.disp_raw,
        }

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> "RegimeCondition":
        raise NotImplementedError("Use detect_regime() instead.")

    def label(self) -> str:
        """Human-readable label like '强牛+高波+大盘+动量'."""
        trend_map = {
            "strong_bull": "强牛", "bull": "牛市", "weak_bull": "弱牛",
            "mixed": "震荡",
            "weak_bear": "弱熊", "bear": "熊市", "strong_bear": "强熊",
        }
        vol_map = {"high": "高波", "moderate": "中波", "low": "低波"}
        size_map = {"large": "大盘", "small": "小盘", "balanced": "均衡"}
        style_map = {"momentum": "动量", "reversal": "反转", "balanced": "均衡"}
        parts = [
            trend_map.get(self.trend, self.trend),
            vol_map.get(self.volatility, self.volatility),
            size_map.get(self.size, self.size),
            style_map.get(self.style, self.style),
        ]
        return "+".join(p for p in parts if p)


# ─── Data loading ──────────────────────────────────────────────────────────


def _load_index(name: str) -> pd.DataFrame:
    path = _INDEX_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Index data not found: {path}")
    df = pd.read_parquet(path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date").reset_index(drop=True)
    if "returns" not in df.columns or df["returns"].isna().all():
        df["returns"] = df["close"].pct_change().fillna(0)
    return df


def _load_benchmark(name: str) -> pd.Series:
    """Load benchmark daily returns, preferring index constituent data for historical coverage."""
    # Prefer index constituent data (full history) over pre-computed benchmark (2024 only)
    index_map = {"hs300": "sh000300", "csi1000": "sh000852", "zz500": "sh000905"}
    fn = index_map.get(name)
    if fn:
        idx_path = _INDEX_DIR / f"{fn}.parquet"
        if idx_path.exists():
            df = pd.read_parquet(idx_path)
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            ret = df.groupby("trade_date")["pct_change"].mean().sort_index()
            ret.name = "daily_return"
            return ret
    # Fallback to pre-computed benchmark parquet
    path = _BENCHMARK_DIR / f"benchmark_{name}.parquet"
    if path.exists():
        df = pd.read_parquet(path)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.sort_values("trade_date").reset_index(drop=True)
        ret = df.set_index("trade_date")["daily_return"].dropna()
        if len(ret) > 0:
            return ret
    return pd.Series(dtype=float)


# ─── 6-dimension computation helpers ───────────────────────────────────────


def _compute_trend(closes: np.ndarray, idx: int) -> tuple[float, str]:
    """趋势: MA20/MA60 斜率 × 60日收益 → [-1, +1]."""
    lookback = min(60, idx)
    if lookback < 20:
        return 0.0, "mixed"
    ma20 = np.mean(closes[idx - 19: idx + 1])
    ma60 = np.mean(closes[idx - lookback + 1: idx + 1])
    if ma60 == 0:
        return 0.0, "mixed"
    ma_slope = (ma20 / ma60 - 1) * 2
    ret_60d = closes[idx] / closes[idx - lookback + 1] - 1
    trend_raw = float(np.clip(np.tanh((0.6 * ma_slope + 0.4 * ret_60d) * 3), -1, 1))
    if trend_raw > TREND_STRONG_BULL:
        trend = "strong_bull"
    elif trend_raw > TREND_BULL:
        trend = "bull"
    elif trend_raw > 0.05:
        trend = "weak_bull"
    elif trend_raw > -0.05:
        trend = "mixed"
    elif trend_raw > TREND_WEAK_BEAR:
        trend = "weak_bear"
    elif trend_raw > TREND_BEAR:
        trend = "bear"
    else:
        trend = "strong_bear"
    return trend_raw, trend


def _compute_volatility(returns: np.ndarray, idx: int) -> tuple[float, str]:
    """波动率: 20日 vol 在252日历史中的百分位 → [0, 1]."""
    if idx < 20:
        return 0.5, "moderate"
    recent_vol = np.std(returns[idx - 19: idx + 1])
    vol_windows = np.array([
        np.std(returns[i - 19: i + 1])
        for i in range(20, idx + 1)
    ])
    if len(vol_windows) < 10:
        return 0.5, "moderate"
    vol_raw = float(np.clip(np.mean(vol_windows < recent_vol), 0, 1))
    if vol_raw > 0.8:
        vol = "high"
    elif vol_raw > 0.3:
        vol = "moderate"
    else:
        vol = "low"
    return vol_raw, vol


def _build_size_baseline(ret_large: pd.Series, ret_small: pd.Series) -> tuple[np.ndarray, float, float]:
    """Precompute size baseline: all 20d diffs and their percentiles."""
    min_len = min(len(ret_large), len(ret_small))
    all_diffs = []
    for i in range(20, min_len):
        d = ret_small.iloc[i - 19: i + 1].sum() - ret_large.iloc[i - 19: i + 1].sum()
        all_diffs.append(d)
    all_diffs = np.array(all_diffs)
    if len(all_diffs) > 10:
        p5, p95 = np.percentile(all_diffs, 5), np.percentile(all_diffs, 95)
    else:
        p5, p95 = -0.1, 0.1
    if p95 <= p5:
        p5, p95 = -0.1, 0.1
    return all_diffs, float(p5), float(p95)


def _compute_size_at_date(
    ret_large: pd.Series, ret_small: pd.Series,
    date: pd.Timestamp, p5: float, p95: float,
) -> tuple[float, str]:
    """大小盘: 在给定日期的小盘-大盘相对收益 → [-1, +1]."""
    try:
        if date not in ret_large.index or date not in ret_small.index:
            return 0.0, "balanced"
        il = ret_large.index.get_loc(date)
        ism = ret_small.index.get_loc(date)
        sl = ret_large.iloc[max(0, il - 19): il + 1]
        ss = ret_small.iloc[max(0, ism - 19): ism + 1]
        diff = ss.sum() - sl.sum()
        size_raw = float(np.clip((diff - p5) / (p95 - p5) * 2 - 1, -1, 1))
        if size_raw > 0.3:
            size = "small"
        elif size_raw < -0.3:
            size = "large"
        else:
            size = "balanced"
        return size_raw, size
    except Exception:
        return 0.0, "balanced"


def _compute_style(returns: np.ndarray, idx: int) -> tuple[float, str]:
    """风格: 短期收益自相关 → [-1, +1], +1=动量, -1=反转."""
    if idx < 30:
        return 0.0, "balanced"
    r = returns[idx - 24: idx - 4] if idx >= 28 else returns[:idx]
    l = returns[idx - 29: idx - 9] if idx >= 33 else returns[:idx]
    if len(r) < 5 or len(l) < 5:
        return 0.0, "balanced"
    if not HAS_SCIPY:
        # fallback: Pearson correlation
        corr = float(np.corrcoef(r, l)[0, 1]) if len(r) > 3 else 0.0
    else:
        corr, _ = spearmanr(r, l)
    style_raw = float(np.clip(corr * 2, -1, 1))
    if style_raw > STYLE_MOMENTUM:
        style = "momentum"
    elif style_raw < STYLE_REVERSAL:
        style = "reversal"
    else:
        style = "balanced"
    return style_raw, style


def _compute_liquidity(volumes: np.ndarray, idx: int) -> tuple[float, str]:
    """流动性: 成交量的252日历史分位 → [0, 1]."""
    if idx < 20:
        return 0.5, "normal"
    lookback = min(252, idx)
    hist_vol = volumes[idx - lookback + 1: idx + 1]
    p50, p80 = float(np.percentile(hist_vol, 50)), float(np.percentile(hist_vol, 80))
    if p80 <= p50:
        return 0.5, "normal"
    liq_raw = float(np.clip((volumes[idx] - p50) / (p80 - p50), 0, 1))
    if liq_raw > 0.7:
        liquidity = "high"
    elif liq_raw > 0.3:
        liquidity = "normal"
    else:
        liquidity = "low"
    return liq_raw, liquidity


def _compute_dispersion(returns: np.ndarray, idx: int) -> tuple[float, str]:
    """离散度: 5日均化|指数收益|的252日百分位 → [0, 1].

    真实离散度 = 全市场个股截面收益std. 这里用指数 |return| 的5日均值做 proxy:
    比单日值更稳定, 方向与真实离散度一致.
    """
    if idx < 24:
        return 0.5, "normal"
    abs_ret_5d = float(np.mean(np.abs(returns[idx - 4: idx + 1])))
    lookback = min(252, idx)
    hist_abs_5d = np.array([
        float(np.mean(np.abs(returns[i - 4: i + 1])))
        for i in range(24, idx + 1)
    ])
    if len(hist_abs_5d) < 10:
        return 0.5, "normal"
    p50, p80 = float(np.percentile(hist_abs_5d, 50)), float(np.percentile(hist_abs_5d, 80))
    if p80 <= p50:
        return 0.5, "normal"
    disp_raw = float(np.clip((abs_ret_5d - p50) / (p80 - p50), 0, 1))
    if disp_raw > 0.7:
        d = "high"
    elif disp_raw > 0.3:
        d = "normal"
    else:
        d = "low"
    return disp_raw, d


# ─── Public API ────────────────────────────────────────────────────────────


def detect_regime(pool: str = "hs300", date: str | None = None) -> RegimeCondition:
    """统一 regime 检测. 基于指数数据, 快速, 可用于每日定时任务.

    Args:
        pool: 基准指数名称 (hs300 / csi500 / csi1000)
        date: 目标日期, None=最新可用数据

    Returns:
        RegimeCondition with all 6 dimensions.
    """
    index_name = {"hs300": "sh000300", "csi500": "sh000905", "csi1000": "sh000852"}
    fn = index_name.get(pool, "sh000300")

    try:
        hs300 = _load_index(fn)
        if date is not None:
            dt = pd.Timestamp(date)
            mask = hs300["trade_date"] <= dt
            if mask.sum() == 0:
                logger.warning(f"No data before {date} for {pool}, using latest")
            else:
                hs300 = hs300[mask].reset_index(drop=True)
    except FileNotFoundError:
        logger.error(f"Index data not found for {pool}, returning default regime")
        return RegimeCondition()

    idx = len(hs300) - 1
    if idx < 60:
        logger.warning(f"Insufficient data ({idx+1} days) for regime detection")
        return RegimeCondition()

    closes = hs300["close"].values
    returns = hs300["returns"].fillna(0).values
    volumes = hs300["volume"].values

    trend_raw, trend = _compute_trend(closes, idx)
    vol_raw, vol = _compute_volatility(returns, idx)
    liq_raw, liq = _compute_liquidity(volumes, idx)
    style_raw, style = _compute_style(returns, idx)

    # Size: need HS300 + CSI1000 (or CSI500 as fallback)
    size_raw, size = 0.0, "balanced"
    try:
        ret_large = _load_benchmark("hs300")
        today = hs300["trade_date"].iloc[idx]
        # Try CSI1000 first; if the target date isn't covered, fall back to CSI500
        ret_small = _load_benchmark("csi1000")
        if today not in ret_small.index:
            ret_small = _load_benchmark("zz500")
        if len(ret_small) > 0 and today in ret_small.index:
            _, p5, p95 = _build_size_baseline(ret_large, ret_small)
            size_raw, size = _compute_size_at_date(ret_large, ret_small, today, p5, p95)
    except Exception as e:
        logger.debug(f"Size dim computation failed: {e}")

    # Dispersion: proxy from HS300 return structure
    disp_raw, disp = _compute_dispersion(returns, idx)

    return RegimeCondition(
        trend=trend, volatility=vol, size=size, style=style,
        liquidity=liq, dispersion=disp,
        trend_raw=trend_raw, vol_raw=vol_raw, size_raw=size_raw,
        style_raw=style_raw, liq_raw=liq_raw, disp_raw=disp_raw,
    )


def detect_regime_historical(
    pool: str = "hs300",
    start: str = "2005-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """Compute regime for every trading day in [start, end] — vectorized.

    Returns:
        DataFrame with columns: trade_date, trend, volatility, size, style,
        liquidity, dispersion, trend_raw, ..., and a 'label' column.
    """
    index_name = {"hs300": "sh000300", "csi500": "sh000905", "csi1000": "sh000852"}
    fn = index_name.get(pool, "sh000300")
    ts_start = pd.Timestamp(start)
    # BUG-AUDIT (2026-06-06): the previous default
    # ``pd.Timestamp("2026-12-31")`` was a future date that silently
    # widened the output window to include any rows added to the index
    # parquet past the run date — a look-ahead bias for any consumer
    # that compared today's regime to a historical baseline. Default to
    # today so the caller gets "now" as the natural upper bound; the
    # parquet loader still returns whatever rows actually exist, no
    # earlier than ts_start and no later than ts_end.
    ts_end = pd.Timestamp(end) if end else pd.Timestamp(datetime.now().date().isoformat())
    try:
        hs300 = _load_index(fn)
    except FileNotFoundError:
        return pd.DataFrame()

    # Load extra data before start for lookback (252d), then filter output
    earliest_lookback = ts_start - pd.Timedelta(days=400)
    hs300 = hs300[hs300["trade_date"] >= earliest_lookback].reset_index(drop=True)
    output_mask = (hs300["trade_date"] >= ts_start) & (hs300["trade_date"] <= ts_end)

    if len(hs300) < 60:
        return pd.DataFrame()

    closes = hs300["close"].values
    returns = hs300["returns"].fillna(0).values
    volumes = hs300["volume"].values
    dates = hs300["trade_date"].values
    n = len(hs300)

    # ── Trend: vectorized ──
    ma20 = pd.Series(closes).rolling(20, min_periods=5).mean().values
    ma60 = pd.Series(closes).rolling(60, min_periods=10).mean().values
    ret_60d = pd.Series(closes).pct_change(59).values
    ma_slope = np.where(ma60 != 0, (ma20 / ma60 - 1) * 2, 0)
    trend_vec = np.clip(np.tanh((0.6 * ma_slope + 0.4 * np.nan_to_num(ret_60d, 0)) * 3), -1, 1)

    # ── Vol: vectorized rolling std ──
    vol_series = pd.Series(returns ** 2).rolling(20, min_periods=5).mean().values ** 0.5
    vol_expanded = np.full(n, np.nan)
    for i in range(20, n):
        window = vol_series[20:i + 1]
        vol_expanded[i] = np.nanmean(window < vol_series[i]) if len(window) > 0 else 0.5
    vol_vec = np.clip(np.nan_to_num(vol_expanded, 0.5), 0, 1)

    # ── Liquidity: vectorized (252d percentile) ──
    liq_vec = np.full(n, 0.5)
    for i in range(60, n):
        lookback = min(252, i)
        hist = volumes[i - lookback + 1: i + 1]
        p50, p80 = np.percentile(hist, 50), np.percentile(hist, 80)
        if p80 > p50:
            liq_vec[i] = np.clip((volumes[i] - p50) / (p80 - p50), 0, 1)

    # ── Style: vectorized short-term autocorrelation ──
    style_vec = np.zeros(n)
    for i in range(30, n):
        r = returns[i - 24:i - 4]
        l = returns[i - 29:i - 9]
        if len(r) > 5 and len(l) > 5:
            if HAS_SCIPY:
                corr, _ = spearmanr(r, l)
            else:
                corr = float(np.corrcoef(r, l)[0, 1]) if len(r) > 3 else 0.0
            style_vec[i] = float(np.clip(corr * 2, -1, 1))

    # ── Dispersion: vectorized (5d smoothed) ──
    abs_ret_5d = pd.Series(np.abs(returns)).rolling(5, min_periods=3).mean().values
    disp_vec = np.full(n, 0.5)
    for i in range(60, n):
        lookback = min(252, i)
        hist = abs_ret_5d[i - lookback + 1: i + 1]
        p50, p80 = np.percentile(hist, 50), np.percentile(hist, 80)
        if p80 > p50:
            disp_vec[i] = np.clip((abs_ret_5d[i] - p50) / (p80 - p50), 0, 1)

    # ── Size: precompute baseline ──
    size_raw_vec = np.zeros(n)
    try:
        ret_large = _load_benchmark("hs300")
        try:
            ret_small = _load_benchmark("csi1000")
        except Exception:
            ret_small = _load_benchmark("zz500")
        if len(ret_small) > 0:
            _, p5, p95 = _build_size_baseline(ret_large, ret_small)
            for i in range(20, n):
                d = pd.Timestamp(dates[i])
                sr, _ = _compute_size_at_date(ret_large, ret_small, d, p5, p95)
                size_raw_vec[i] = sr
    except Exception:
        pass

    # ── Discretize ──
    def _discretize_trend(v):
        if v > TREND_STRONG_BULL: return "strong_bull"
        if v > TREND_BULL: return "bull"
        if v > 0.05: return "weak_bull"
        if v > -0.05: return "mixed"
        if v > TREND_WEAK_BEAR: return "weak_bear"
        if v > TREND_BEAR: return "bear"
        return "strong_bear"

    def _discretize_vol(v):
        if v > 0.8: return "high"
        if v > 0.3: return "moderate"
        return "low"

    def _discretize_liq(v):
        if v > 0.7: return "high"
        if v > 0.3: return "normal"
        return "low"

    def _discretize_disp(v):
        if v > 0.7: return "high"
        if v > 0.3: return "normal"
        return "low"

    def _discretize_style(v):
        if v > STYLE_MOMENTUM: return "momentum"
        if v < STYLE_REVERSAL: return "reversal"
        return "balanced"

    def _discretize_size(v):
        if v > 0.3: return "small"
        if v < -0.3: return "large"
        return "balanced"

    rows = []
    for i in range(60, n):
        rc = RegimeCondition(
            trend=_discretize_trend(trend_vec[i]),
            volatility=_discretize_vol(vol_vec[i]),
            size=_discretize_size(size_raw_vec[i]),
            style=_discretize_style(style_vec[i]),
            liquidity=_discretize_liq(liq_vec[i]),
            dispersion=_discretize_disp(disp_vec[i]),
            trend_raw=float(trend_vec[i]),
            vol_raw=float(vol_vec[i]),
            size_raw=float(size_raw_vec[i]),
            style_raw=float(style_vec[i]),
            liq_raw=float(liq_vec[i]),
            disp_raw=float(disp_vec[i]),
        )
        row = {"trade_date": pd.Timestamp(dates[i])}
        row.update(rc.to_dict())
        row["label"] = rc.label()
        rows.append(row)

    result = pd.DataFrame(rows)
    if len(result) > 0 and output_mask.any():
        result = result[result["trade_date"].isin(hs300[output_mask]["trade_date"])].reset_index(drop=True)
    return result


def match_regime(current: RegimeCondition, condition: RegimeCondition) -> bool:
    """Partial matching: condition 中非空的维度必须匹配 current.

    匹配规则:
      - 空字符串 = 不限制 (该维度总是匹配)
      - trend/volatility/size/style/liquidity/dispersion 各自独立匹配
    """
    checks = {
        "trend": (current.trend, condition.trend),
        "volatility": (current.volatility, condition.volatility),
        "size": (current.size, condition.size),
        "style": (current.style, condition.style),
        "liquidity": (current.liquidity, condition.liquidity),
        "dispersion": (current.dispersion, condition.dispersion),
    }
    for dim, (cur_val, cond_val) in checks.items():
        if cond_val and cur_val != cond_val:
            return False
    return True


def label(regime: RegimeCondition | dict) -> str:
    """Shortcut to get human-readable label."""
    if isinstance(regime, dict):
        return RegimeCondition(**regime).label()
    return regime.label()
