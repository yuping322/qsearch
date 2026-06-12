"""TimingGate — 交易时机决策

决定是否在当前时间窗口执行交易。
支持混合模式：默认周频调仓，PoisonGuard 紧急事件时立即调仓。
"""
from __future__ import annotations

import logging
from datetime import datetime, date

from qsearch.portfolio._config import PortfolioConfig

logger = logging.getLogger(__name__)


class TimingGate:
    """交易时机门禁"""

    def __init__(self, config: PortfolioConfig | None = None):
        self.config = config or PortfolioConfig()

    def should_trade(
        self,
        trade_date: str,
        force: bool = False,
        poison_severity: str = "none",
    ) -> tuple[bool, str]:
        """判断是否应该执行交易

        Args:
            trade_date: 交易日
            force: 是否强制交易（如 PoisonGuard 紧急事件）
            poison_severity: PoisonGuard 严重级别

        Returns:
            (should_trade, reason)
        """
        # ── 紧急事件：PoisonGuard 触发 ──
        if poison_severity in ("critical", "liquidate"):
            return True, f"PoisonGuard紧急调仓: severity={poison_severity}"

        # ── 强制交易 ──
        if force:
            return True, "强制交易"

        # ── 按频率判断 ──
        freq = self.config.trade_frequency
        if freq == "daily":
            return True, "日频调仓"

        if freq == "weekly":
            return self._check_weekly(trade_date)

        if freq == "biweekly":
            return self._check_biweekly(trade_date)

        if freq == "monthly":
            return self._check_monthly(trade_date)

        return False, f"未知交易频率: {freq}"

    def _check_weekly(self, trade_date_str: str) -> tuple[bool, str]:
        """周频：检查是否在指定交易日"""
        try:
            dt = datetime.strptime(trade_date_str, "%Y-%m-%d")
            weekday = dt.strftime("%A")  # Monday, Tuesday, ...
            allowed = self.config.weekly_trade_days
            if weekday in allowed:
                return True, f"周频调仓: {weekday}"
            return False, f"非交易日: {weekday} (允许: {allowed})"
        except ValueError:
            return False, f"无效日期: {trade_date_str}"

    def _check_biweekly(self, trade_date_str: str) -> tuple[bool, str]:
        """双周频：每两周的周五"""
        try:
            dt = datetime.strptime(trade_date_str, "%Y-%m-%d")
            # 每两周的周五
            if dt.weekday() == 4 and (dt.day // 7) % 2 == 0:
                return True, "双周频调仓"
            return False, "非双周调仓日"
        except ValueError:
            return False, f"无效日期: {trade_date_str}"

    def _check_monthly(self, trade_date_str: str) -> tuple[bool, str]:
        """月频：每月最后一个交易日"""
        try:
            dt = datetime.strptime(trade_date_str, "%Y-%m-%d")
            # 简单实现：每月最后一个周五
            if dt.weekday() == 4:
                # 检查是否是当月最后一个周五
                next_friday = dt.replace(day=dt.day + 7)
                if next_friday.month != dt.month:
                    return True, "月频调仓（最后一个周五）"
            return False, "非月频调仓日"
        except ValueError:
            return False, f"无效日期: {trade_date_str}"

    def validate_session(self, current_time: str | None = None) -> tuple[bool, str]:
        """验证当前是否在允许的交易时段内

        Args:
            current_time: 当前时间 (HH:MM)，None 表示允许

        Returns:
            (valid, reason)
        """
        session = self.config.trade_session
        if session == "any":
            return True, "全天可交易"

        if session == "close_auction":
            if current_time is None:
                return True, "收盘竞价时段（未指定时间）"
            start = self.config.close_auction_start
            end = self.config.close_auction_end
            if start <= current_time <= end:
                return True, f"收盘竞价时段 ({start}-{end})"
            return False, f"非收盘竞价时段 (当前 {current_time}, 允许 {start}-{end})"

        if session == "open_auction":
            if current_time is None:
                return True, "开盘集合竞价时段（未指定时间）"
            if "09:15" <= current_time <= "09:25":
                return True, "开盘集合竞价时段 (09:15-09:25)"
            return False, f"非开盘集合竞价时段 (当前 {current_time})"

        return False, f"未知交易时段: {session}"
