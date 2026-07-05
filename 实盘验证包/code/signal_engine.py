# signal_engine.py — Rolling IC-weighted signal fusion with regime adaptation
# Fixes: multiple testing bias, IC decay tracking, dynamic weights

import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA, SIGNAL_CONFIG, FUSION, ALL_SIGNALS
from data_pipeline import DataPipeline


class SignalEngine:
    def __init__(self, pipeline=None):
        self.pipeline = pipeline or DataPipeline().load()
        self.panel = self.pipeline.panel
        self.rolling_ics = {}

    def update_rolling_ics(self, df=None, window=None):
        if df is None:
            df = self.panel
        window = window or FUSION["rolling_ic_window"]
        self.rolling_ics = self.pipeline.get_all_signal_ics(df, window)
        return self.rolling_ics

    def get_signal_group_ics(self, date=None):
        if not self.rolling_ics:
            self.update_rolling_ics()
        if date is None:
            date = self.panel["trade_date"].max()
        date = pd.Timestamp(date)
        result = {}
        for group_name, signals in SIGNAL_CONFIG.items():
            group_ics = []
            for sig in signals:
                if sig not in self.rolling_ics:
                    continue
                ic_df = self.rolling_ics[sig]
                row = ic_df[ic_df["date"] <= date]
                if len(row) == 0:
                    continue
                latest = row.iloc[-1]
                group_ics.append({
                    "signal": sig,
                    "rolling_mean_ic": latest.get("rolling_mean_ic", 0),
                    "rolling_ir": latest.get("rolling_ir", 0),
                    "rolling_pos_ratio": latest.get("rolling_pos_ratio", 50),
                    "n_days": len(ic_df),
                })
            result[group_name] = group_ics
        return result

    def compute_fused_signal(self, df, date=None):
        if date is None:
            date = self.panel["trade_date"].max()
        date = pd.Timestamp(date)
        group_ic_data = self.get_signal_group_ics(date)
        result = df[["trade_date", "stock_code"]].copy()
        result["composite_score"] = 0.0
        result["n_signals"] = 0
        total_weight = 0.0
        for group_name, weight in FUSION["signal_groups"].items():
            signals = SIGNAL_CONFIG.get(group_name, [])
            available = [s for s in signals if s in df.columns]
            if len(available) == 0:
                continue
            group_ics = group_ic_data.get(group_name, [])
            group_scores = []
            group_count = 0
            for sig in available:
                sig_data = df[sig].copy()
                mask = sig_data.notna()
                if mask.sum() < 10:
                    continue
                
                # Industry-neutral z-score (removes industry-level beta)
                industry_neutral = FUSION.get("industry_neutral", False)
                if industry_neutral and "industry" in df.columns:
                    grp = df["industry"]
                    ind_means = sig_data.groupby(grp).transform("mean")
                    ind_stds = sig_data.groupby(grp).transform("std")
                    market_std = sig_data[mask].std() if mask.any() else 0
                    ind_stds = ind_stds.where(ind_stds > 1e-8, market_std if market_std > 1e-8 else 1.0)
                    zscore = (sig_data - ind_means) / (ind_stds + 1e-8)
                else:
                    mean_val = sig_data[mask].mean()
                    std_val = sig_data[mask].std()
                    zscore = (sig_data - mean_val) / (std_val + 1e-8) if std_val > 1e-8 else sig_data * 0
                
                sig_ir = 0
                for gic in group_ics:
                    if gic["signal"] == sig and not np.isnan(gic["rolling_ir"]) and gic["rolling_ir"] > 0:
                        sig_ir = gic["rolling_ir"]
                group_scores.append(zscore.fillna(0) * max(sig_ir, 0.01))
                group_count += 1
            if group_count == 0:
                continue
            group_avg = pd.concat(group_scores, axis=1).mean(axis=1)
            adj_weight = weight * min(group_count / len(signals), 1.0)
            result["composite_score"] += group_avg * adj_weight
            total_weight += adj_weight
            result["n_signals"] += group_count
        if total_weight > 0:
            result["composite_score"] /= total_weight
        result["rank_score"] = result["composite_score"].rank(pct=True)
        return result.sort_values("rank_score", ascending=False)

    def get_circuit_breaker_status(self, date=None):
        if date is None:
            date = self.panel["trade_date"].max()
        date = pd.Timestamp(date)
        if not self.rolling_ics:
            self.update_rolling_ics()
        pos = 0
        total = 0
        low_ir = 0
        for sig, ic_df in self.rolling_ics.items():
            row = ic_df[ic_df["date"] <= date]
            if len(row) == 0:
                continue
            latest = row.iloc[-1]
            total += 1
            ri = latest.get("rolling_mean_ic", -1)
            ir = latest.get("rolling_ir", -1)
            if ri > 0:
                pos += 1
            if ir < 0.1:
                low_ir += 1
        pos_ratio = pos / max(total, 1)
        can_trade = pos_ratio >= FUSION["min_positive_ic_ratio"]
        warnings = []
        if not can_trade:
            warnings.append(f"Pos IC {pos}/{total} below threshold")
        if low_ir / max(total, 1) > 0.5:
            warnings.append(f"Low IR {low_ir}/{total}")
        return {
            "can_trade": can_trade, "positive_ic_ratio": round(pos_ratio, 3),
            "n_signals": total, "n_positive": pos, "n_low_ir": low_ir, "warnings": warnings,
        }

    def get_latest_picks(self, date=None):
        if date is None:
            date = self.panel["trade_date"].max()
        date = pd.Timestamp(date)
        latest = self.panel[self.panel["trade_date"] == date].copy()
        if len(latest) == 0:
            latest_date = self.panel["trade_date"].max()
            latest = self.panel[self.panel["trade_date"] == latest_date].copy()
            date = latest_date
        fused = self.compute_fused_signal(latest, date)
        cb = self.get_circuit_breaker_status(date)
        top_n = FUSION["top_n_picks"]
        picks = fused.head(top_n).copy()
        return {
            "date": str(date)[:10], "n_stocks": len(latest),
            "circuit_breaker": cb, "n_picks": len(picks), "picks": picks,
            "latest_ics": self.get_signal_group_ics(date),
        }

    def estimate_sharpe(self, date=None):
        if date is None:
            date = self.panel["trade_date"].max()
        if not self.rolling_ics:
            self.update_rolling_ics()
        date = pd.Timestamp(date)
        latest = self.panel[self.panel["trade_date"] == date]
        fwd_col = DATA["fwd_ret_col"]
        cs_vol = latest[fwd_col].std() * np.sqrt(252 / 5) if fwd_col in latest.columns and len(latest) > 0 else 0.15
        ics = []
        for sig, ic_df in self.rolling_ics.items():
            row = ic_df[ic_df["date"] <= date]
            if len(row) > 0:
                v = row.iloc[-1].get("rolling_mean_ic", 0)
                if not np.isnan(v):
                    ics.append(v)
        avg_ic = np.mean(ics) if ics else 0
        est_sharpe = avg_ic * np.sqrt(252 / 5) * 2.0
        return {"est_sharpe": round(est_sharpe, 3), "avg_ic": round(avg_ic, 4), "cs_vol": round(cs_vol, 4), "n_sig": len(ics)}


if __name__ == "__main__":
    print("=== Signal Engine ===")
    se = SignalEngine()
    se.update_rolling_ics()
    cb = se.get_circuit_breaker_status()
    print(f"Circuit breaker: trade={cb['can_trade']}, pos_ic={cb['positive_ic_ratio']:.1%}")
    picks = se.get_latest_picks()
    print(f"Picks ({picks['date']}): top {len(picks['picks'])}, "
          f"range={picks['picks']['rank_score'].min():.3f}-{picks['picks']['rank_score'].max():.3f}")
    sp = se.estimate_sharpe()
    print(f"Est Sharpe: {sp['est_sharpe']} (IC={sp['avg_ic']})")
