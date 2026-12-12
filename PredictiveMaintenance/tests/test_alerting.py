import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import httpx
from src.alerting.service import AlertService
from src.alerting.storage import AlertStorage
from src.config import Settings
from src.schemas import PredictionResult, RiskDriver


def _make_prediction(machine_id: str, prob: float, ts: datetime) -> PredictionResult:
    return PredictionResult(
        machine_id=machine_id,
        machine_name="Test Spindle",
        location="Bay 1",
        timestamp=ts,
        failure_probability=prob,
        predicted_failure_24h=prob >= 0.70,
        status="CRITICAL" if prob >= 0.70 else "HEALTHY",
        drift_score=3.5 if prob >= 0.70 else 0.4,
        drifted_sensors=["vibration_mm_s"] if prob >= 0.70 else [],
        imputed_sensors=[],
        sensors={"temperature_c": 94.0, "vibration_mm_s": 7.5},
        top_drivers=[
            RiskDriver(
                sensor="vibration_mm_s",
                label="Vibration",
                value=7.5,
                unit="mm/s",
                z_score=16.1,
                contribution_score=4.2,
            )
        ],
    )


def test_alert_threshold_cooldown_and_webhook_dispatch(tmp_path: Path) -> None:
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    settings = Settings(
        alert_threshold=0.70,
        alert_cooldown_seconds=30,
        alert_webhook_url="https://hooks.example.test/alerts",
        sqlite_db_path=str(tmp_path / "alerts.db"),
    )
    storage = AlertStorage(settings.sqlite_db_path)

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=transport) as client:
            service = AlertService(settings=settings, storage=storage, http_client=client)
            t0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)

            # 1. Below threshold -> no alert
            res_low = await service.evaluate_and_alert(_make_prediction("M-101", 0.55, t0))
            assert res_low is None
            assert len(captured_payloads) == 0

            # 2. Exceeds threshold -> fires alert + webhook
            res_high = await service.evaluate_and_alert(_make_prediction("M-101", 0.86, t0 + timedelta(seconds=2)))
            assert res_high is not None
            assert res_high.webhook_status == "delivered"
            assert res_high.webhook_http_code == 200
            assert len(captured_payloads) == 1
            assert captured_payloads[0]["machine_id"] == "M-101"

            # 3. Within cooldown -> suppressed
            res_dedup = await service.evaluate_and_alert(_make_prediction("M-101", 0.91, t0 + timedelta(seconds=10)))
            assert res_dedup is None
            assert len(captured_payloads) == 1

            # 4. After cooldown -> fires again
            res_after = await service.evaluate_and_alert(_make_prediction("M-101", 0.89, t0 + timedelta(seconds=40)))
            assert res_after is not None
            assert len(captured_payloads) == 2

            # 5. Acknowledge persisted alert
            acked = storage.acknowledge_alert(res_high.id)
            assert acked is not None
            assert acked.status == "ACKNOWLEDGED"

    asyncio.run(scenario())
