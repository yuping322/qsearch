"""AlertManager — 告警管理

对应深化设计 §4.8。
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta

from qsearch.monitor._models import Alert


class AlertManager:
    """告警管理 — 告警创建、去重、确认、升级"""

    def __init__(self):
        self._alerts: dict[str, Alert] = {}
        self._cooldowns: dict[str, datetime] = {}

    def create_alert(
        self,
        alert_type: str,
        severity: str,
        title: str,
        message: str,
        related_factor: str | None = None,
        related_pool: str | None = None,
        cooldown_hours: int = 24,
    ) -> Alert | None:
        """创建告警（带冷却去重）

        Returns:
            Alert 如果创建成功，None 如果在冷却期内
        """
        # 冷却检查
        cooldown_key = f"{alert_type}:{severity}"
        if cooldown_key in self._cooldowns:
            elapsed = datetime.now() - self._cooldowns[cooldown_key]
            if elapsed < timedelta(hours=cooldown_hours):
                return None

        alert = Alert(
            alert_id=str(uuid.uuid4())[:8],
            alert_type=alert_type,
            severity=severity,
            title=title,
            message=message,
            timestamp=datetime.now().isoformat(),
            related_factor=related_factor,
            related_pool=related_pool,
        )
        self._alerts[alert.alert_id] = alert
        self._cooldowns[cooldown_key] = datetime.now()
        return alert

    def acknowledge(self, alert_id: str) -> bool:
        """确认告警"""
        if alert_id in self._alerts:
            self._alerts[alert_id].acknowledged = True
            return True
        return False

    def resolve(self, alert_id: str) -> bool:
        """解决告警"""
        if alert_id in self._alerts:
            self._alerts[alert_id].resolved = True
            return True
        return False

    def get_active_alerts(self, alert_type: str | None = None) -> list[Alert]:
        """获取活跃（未解决）告警"""
        alerts = [a for a in self._alerts.values() if not a.resolved]
        if alert_type:
            alerts = [a for a in alerts if a.alert_type == alert_type]
        return sorted(alerts, key=lambda a: a.timestamp, reverse=True)

    def get_alerts_by_severity(self, severity: str) -> list[Alert]:
        """按严重级别获取告警"""
        return [a for a in self._alerts.values() if a.severity == severity and not a.resolved]
