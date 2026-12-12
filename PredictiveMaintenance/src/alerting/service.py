import asyncio
from datetime import datetime, timezone
from email.message import EmailMessage
import logging
import smtplib
from typing import Optional
import httpx
from src.alerting.storage import AlertStorage
from src.config import Settings
from src.schemas import AlertRecord, PredictionResult


logger = logging.getLogger(__name__)


class AlertService:
    """Evaluates predictions against the configured threshold and dispatches deduplicated alerts."""

    def __init__(
        self,
        settings: Settings,
        storage: AlertStorage,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.threshold = settings.alert_threshold
        self.cooldown_seconds = settings.alert_cooldown_seconds
        self._last_alert_ts: dict[str, datetime] = {}
        self._owns_client = http_client is None
        self._http_client = http_client or httpx.AsyncClient(timeout=5.0)

    async def close(self) -> None:
        if self._owns_client:
            await self._http_client.aclose()

    def set_threshold(self, threshold: float) -> float:
        self.threshold = round(float(threshold), 2)
        return self.threshold

    async def evaluate_and_alert(self, prediction: PredictionResult) -> Optional[AlertRecord]:
        if prediction.failure_probability < self.threshold:
            return None

        now = prediction.timestamp if prediction.timestamp.tzinfo else prediction.timestamp.replace(tzinfo=timezone.utc)
        last_ts = self._last_alert_ts.get(prediction.machine_id)
        if last_ts is not None and (now - last_ts).total_seconds() < self.cooldown_seconds:
            return None

        self._last_alert_ts[prediction.machine_id] = now
        severity = "CRITICAL" if prediction.failure_probability >= max(0.85, self.threshold + 0.12) else "HIGH"

        driver_summary = ", ".join(
            f"{d.label}={d.value}{d.unit} ({d.z_score}σ)" for d in prediction.top_drivers[:2]
        )
        message = (
            f"{prediction.machine_name} ({prediction.machine_id}) predicted 24h failure probability "
            f"{prediction.failure_probability:.1%} exceeded threshold {self.threshold:.0%}. "
            f"Top drivers: {driver_summary}."
        )

        alert = self.storage.insert_alert(
            machine_id=prediction.machine_id,
            machine_name=prediction.machine_name,
            timestamp=now,
            failure_probability=prediction.failure_probability,
            threshold=self.threshold,
            severity=severity,
            message=message,
            top_drivers=prediction.top_drivers,
        )

        webhook_status, webhook_code = await self._dispatch_webhook(alert, prediction)
        email_status = await self._dispatch_email(alert)

        self.storage.update_delivery_status(
            alert_id=alert.id,
            webhook_status=webhook_status,
            webhook_http_code=webhook_code,
            email_status=email_status,
        )

        alert.webhook_status = webhook_status
        alert.webhook_http_code = webhook_code
        alert.email_status = email_status
        return alert

    async def _dispatch_webhook(self, alert: AlertRecord, prediction: PredictionResult) -> tuple[str, Optional[int]]:
        url = self.settings.alert_webhook_url.strip()
        if not url:
            return ("disabled", None)

        payload = {
            "event": "predictive_maintenance.failure_alert",
            "alert_id": alert.id,
            "severity": alert.severity,
            "machine_id": alert.machine_id,
            "machine_name": alert.machine_name,
            "location": prediction.location,
            "failure_probability": alert.failure_probability,
            "threshold": alert.threshold,
            "timestamp_utc": alert.timestamp.isoformat(),
            "message": alert.message,
            "top_drivers": [d.model_dump() for d in alert.top_drivers],
            "sensors": prediction.sensors,
        }

        last_code: Optional[int] = None
        for attempt in range(2):
            try:
                response = await self._http_client.post(url, json=payload)
                last_code = response.status_code
                if 200 <= response.status_code < 300:
                    return ("delivered", response.status_code)
            except Exception as exc:
                logger.warning("Webhook delivery attempt %d failed for alert %d: %s", attempt + 1, alert.id, exc)

            if attempt == 0:
                await asyncio.sleep(0.25)

        return ("failed", last_code)

    async def _dispatch_email(self, alert: AlertRecord) -> str:
        if not self.settings.smtp_host.strip() or not self.settings.alert_email_to.strip():
            return "disabled"

        def _send_sync() -> None:
            msg = EmailMessage()
            msg["Subject"] = f"[{alert.severity}] Predictive Maintenance Alert: {alert.machine_id}"
            msg["From"] = self.settings.alert_email_from
            msg["To"] = self.settings.alert_email_to
            msg.set_content(alert.message)

            with smtplib.SMTP(self.settings.smtp_host, self.settings.smtp_port, timeout=5) as server:
                if self.settings.smtp_use_tls:
                    server.starttls()
                if self.settings.smtp_username:
                    server.login(self.settings.smtp_username, self.settings.smtp_password)
                server.send_message(msg)

        try:
            await asyncio.to_thread(_send_sync)
            return "sent"
        except Exception as exc:
            logger.warning("SMTP email dispatch failed for alert %d: %s", alert.id, exc)
            return "failed"
