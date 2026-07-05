# risk_manager.py — Position sizing, stop-loss, drawdown control, circuit breaker

import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RISK, FUSION


class RiskManager:
    def __init__(self):
        self.capital = 1_000_000.0
        self.positions = {}
        self.trade_log = []
        self.drawdown_pct = 0.0
        self.peak_capital = self.capital
        self.peak_nav = 1.0
        self.nav_series = [1.0]

    def sync_nav(self, current_nav):
        self.nav_series.append(current_nav)
        n = len(self.nav_series)
        dd = (self.nav_series[-2] - current_nav) / self.nav_series[-2] if n >= 2 else 0
        self.drawdown_pct = dd
        if current_nav > self.peak_nav:
            self.peak_nav = current_nav
        peak_dd = (self.peak_nav - current_nav) / self.peak_nav
        return {"nav": current_nav, "dd": round(dd * 100, 2), "peak_dd": round(peak_dd * 100, 2)}

    def check_limits(self, ic_status):
        cb = RISK["circuit_breaker"]
        triggered = False
        reasons = []
        pos_ratio = ic_status.get("positive_ic_ratio", 1)
        if pos_ratio < FUSION["min_positive_ic_ratio"]:
            triggered = True
            reasons.append(f"Low IC ratio: {pos_ratio:.1%}")
        return {"triggered": triggered, "reasons": reasons}

    def compute_positions(self, picks_df, capital=None):
        if capital is None:
            capital = self.capital
        n = len(picks_df)
        if n == 0:
            return picks_df.copy()
        result = picks_df.copy()
        base_w = (1.0 - RISK["cash_reserve_pct"]) / n
        result["target_w"] = min(base_w, RISK["max_position_pct"])
        result["target_val"] = result["target_w"] * capital
        result["stop_loss"] = result["target_val"] * abs(RISK["stock_stop_loss_pct"])
        return result

    def log_trade(self, date, stock, action, shares, price, reason=""):
        self.trade_log.append({"date": date, "stock": stock, "action": action,
                               "shares": shares, "price": price, "reason": reason})

    def summary(self):
        return {"capital": self.capital, "dd": round(self.drawdown_pct * 100, 2),
                "peak_nav": round(self.peak_nav, 4), "n_trades": len(self.trade_log)}
