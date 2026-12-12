import json
from pathlib import Path
from fastapi.testclient import TestClient
import httpx
from src.api.main import create_app
from src.config import Settings


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_api_end_to_end_ingest_alert_and_dashboard(tmp_path: Path) -> None:
    webhook_hits: list[dict] = []

    def mock_webhook(request: httpx.Request) -> httpx.Response:
        webhook_hits.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(202, json={"accepted": True})

    settings = Settings(
        stream_mode="manual",
        model_path=str(ROOT_DIR / "artifacts" / "model.joblib"),
        metrics_path=str(ROOT_DIR / "artifacts" / "model_metrics.json"),
        sqlite_db_path=str(tmp_path / "test_api.db"),
        alert_threshold=0.70,
        alert_cooldown_seconds=10,
        alert_webhook_url="https://webhook.test/pm",
    )

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_webhook))
    app = create_app(
        settings_override=settings,
        alert_http_client=mock_client,
        enable_background_stream=False,
    )

    with TestClient(app) as client:
        # Dashboard & health endpoints
        home = client.get("/")
        assert home.status_code == 200
        assert "Predictive Maintenance Console" in home.text

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # Ingest healthy reading (with a missing oil_viscosity_cst packet)
        healthy_resp = client.post(
            "/api/telemetry",
            json={
                "machine_id": "M-101",
                "temperature_c": 65.5,
                "vibration_mm_s": 1.85,
                "pressure_bar": 102.0,
                "rpm": 1500.0,
                "current_amps": 21.0,
                "acoustic_db": 62.0,
                "oil_viscosity_cst": None,
            },
        )
        assert healthy_resp.status_code == 200
        healthy_data = healthy_resp.json()
        assert healthy_data["prediction"]["imputed_sensors"] == ["oil_viscosity_cst"]
        assert healthy_data["alert"] is None

        # Inject fault on M-101 multiple ticks until probability crosses 0.70 and fires alert
        alert_id = None
        for _ in range(7):
            fault_resp = client.post("/api/machines/M-101/inject-fault", json={"mode": "degradation"})
            assert fault_resp.status_code == 200
            body = fault_resp.json()
            if body.get("alert"):
                alert_id = body["alert"]["id"]
                break

        assert alert_id is not None
        assert len(webhook_hits) == 1
        assert webhook_hits[0]["machine_id"] == "M-101"

        # Acknowledge alert
        ack_resp = client.post(f"/api/alerts/{alert_id}/acknowledge")
        assert ack_resp.status_code == 200
        assert ack_resp.json()["status"] == "ACKNOWLEDGED"

        # Update threshold live
        thresh_resp = client.patch("/api/config/threshold", json={"threshold": 0.80})
        assert thresh_resp.status_code == 200
        assert thresh_resp.json()["alert_threshold"] == 0.80

        # Built-in webhook sink endpoint
        sink_resp = client.post("/api/alerts/webhook-sink", json={"alert_id": alert_id, "test": True})
        assert sink_resp.status_code == 200
        assert sink_resp.json()["received"] is True

        deliveries = client.get("/api/alerts/webhook-deliveries")
        assert deliveries.status_code == 200
        assert len(deliveries.json()) == 1

        # Snapshot endpoint reflects machine state and alerts
        snap = client.get("/api/snapshot")
        assert snap.status_code == 200
        assert len(snap.json()["alerts"]) >= 1
