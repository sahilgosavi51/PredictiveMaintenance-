import asyncio
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, AsyncIterator, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import httpx
from src.alerting.service import AlertService
from src.alerting.storage import AlertStorage
from src.config import BASE_DIR, Settings, get_settings
from src.ml.features import SENSOR_METADATA
from src.ml.predictor import DEFAULT_FLEET, FailurePredictor
from src.schemas import (
    AlertRecord,
    FaultInjectionRequest,
    FaultMode,
    PredictionResult,
    SensorPayload,
    ThresholdUpdateRequest,
)
from src.streaming.simulator import TelemetrySimulator


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("predictive_maintenance.api")

WEB_DIR = BASE_DIR / "src" / "web"


class AppRuntimeState:
    def __init__(
        self,
        settings: Settings,
        predictor: FailurePredictor,
        storage: AlertStorage,
        alert_service: AlertService,
        simulator: TelemetrySimulator,
        enable_background_stream: bool,
    ) -> None:
        self.settings = settings
        self.predictor = predictor
        self.storage = storage
        self.alert_service = alert_service
        self.simulator = simulator
        self.enable_background_stream = enable_background_stream
        self.stream_paused = False
        self.latest_predictions: dict[str, PredictionResult] = {}
        self.history: dict[str, deque[dict[str, Any]]] = {
            mid: deque(maxlen=60) for mid in DEFAULT_FLEET
        }
        self.subscribers: set[asyncio.Queue[str]] = set()
        self.stream_task: Optional[asyncio.Task[None]] = None
        self.ingest_lock = asyncio.Lock()

    async def process_telemetry(
        self,
        payload: SensorPayload,
        fault_mode: Optional[str] = None,
    ) -> tuple[PredictionResult, Optional[AlertRecord]]:
        mode_str = fault_mode or self.simulator.get_mode(payload.machine_id).value
        async with self.ingest_lock:
            prediction = self.predictor.predict(
                payload=payload,
                alert_threshold=self.alert_service.threshold,
                fault_mode=mode_str,
            )
            self.latest_predictions[payload.machine_id] = prediction

            machine_hist = self.history.setdefault(payload.machine_id, deque(maxlen=60))
            machine_hist.append(
                {
                    "timestamp": prediction.timestamp.isoformat(),
                    "failure_probability": prediction.failure_probability,
                    "drift_score": prediction.drift_score,
                    **prediction.sensors,
                }
            )

        alert = await self.alert_service.evaluate_and_alert(prediction)
        await self.broadcast_event(
            {
                "type": "telemetry",
                "prediction": prediction.model_dump(mode="json"),
                "alert": alert.model_dump(mode="json") if alert else None,
                "threshold": self.alert_service.threshold,
            }
        )
        return prediction, alert

    async def broadcast_event(self, payload: dict[str, Any]) -> None:
        if not self.subscribers:
            return
        serialized = json.dumps(payload)
        dead: list[asyncio.Queue[str]] = []
        for queue in list(self.subscribers):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(serialized)
            except Exception:
                dead.append(queue)

        for queue in dead:
            self.subscribers.discard(queue)


def create_app(
    settings_override: Optional[Settings] = None,
    alert_http_client: Optional[httpx.AsyncClient] = None,
    enable_background_stream: Optional[bool] = None,
) -> FastAPI:
    settings = settings_override or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        predictor = FailurePredictor(
            model_path=settings.model_path,
            metrics_path=settings.metrics_path,
            window_size_override=settings.rolling_window_size,
        )
        storage = AlertStorage(settings.sqlite_db_path)
        alert_service = AlertService(settings=settings, storage=storage, http_client=alert_http_client)
        simulator = TelemetrySimulator()

        bg_enabled = (
            enable_background_stream
            if enable_background_stream is not None
            else (settings.stream_mode.lower() == "simulated")
        )

        runtime = AppRuntimeState(
            settings=settings,
            predictor=predictor,
            storage=storage,
            alert_service=alert_service,
            simulator=simulator,
            enable_background_stream=bg_enabled,
        )
        app.state.runtime = runtime

        if bg_enabled:
            # Seed 6 warm-up cycles so the dashboard opens with populated rolling windows and charts.
            for _ in range(6):
                for payload, mode in simulator.next_batch():
                    await runtime.process_telemetry(payload, fault_mode=mode.value)

            async def _stream_loop() -> None:
                logger.info(
                    "Simulated telemetry stream started (interval=%.2fs, threshold=%.2f)",
                    settings.stream_interval_seconds,
                    alert_service.threshold,
                )
                while True:
                    try:
                        await asyncio.sleep(settings.stream_interval_seconds)
                        if runtime.stream_paused:
                            continue
                        for payload, mode in simulator.next_batch():
                            await runtime.process_telemetry(payload, fault_mode=mode.value)
                    except asyncio.CancelledError:
                        break
                    except Exception as exc:
                        logger.exception("Error in telemetry stream loop: %s", exc)

            runtime.stream_task = asyncio.create_task(_stream_loop())

        try:
            yield
        finally:
            if runtime.stream_task is not None:
                runtime.stream_task.cancel()
                try:
                    await runtime.stream_task
                except asyncio.CancelledError:
                    pass
            await alert_service.close()

    app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    def _runtime(request: Request) -> AppRuntimeState:
        return request.app.state.runtime

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        rt = _runtime(request)
        return {
            "status": "ok",
            "model_name": rt.predictor.model_name,
            "stream_mode": rt.settings.stream_mode,
            "stream_paused": rt.stream_paused,
            "alert_threshold": rt.alert_service.threshold,
            "machines_tracked": len(rt.latest_predictions),
        }

    @app.get("/api/snapshot")
    async def get_snapshot(request: Request) -> dict[str, Any]:
        rt = _runtime(request)
        machines = [rt.latest_predictions[k].model_dump(mode="json") for k in sorted(rt.latest_predictions)]
        return {
            "machines": machines,
            "history": {k: list(v) for k, v in rt.history.items()},
            "alerts": [a.model_dump(mode="json") for a in rt.storage.list_alerts(limit=40)],
            "webhook_deliveries": rt.storage.list_webhook_deliveries(limit=20),
            "sensor_metadata": SENSOR_METADATA,
            "model_metrics": rt.predictor.metrics,
            "config": {
                "model_name": rt.predictor.model_name,
                "stream_mode": rt.settings.stream_mode,
                "stream_paused": rt.stream_paused,
                "alert_threshold": rt.alert_service.threshold,
                "cooldown_seconds": rt.alert_service.cooldown_seconds,
                "webhook_url": rt.settings.alert_webhook_url,
            },
        }

    @app.post("/api/telemetry")
    async def ingest_telemetry(payload: SensorPayload, request: Request) -> dict[str, Any]:
        rt = _runtime(request)
        prediction, alert = await rt.process_telemetry(payload)
        return {
            "prediction": prediction.model_dump(mode="json"),
            "alert": alert.model_dump(mode="json") if alert else None,
        }

    @app.get("/api/stream")
    async def stream_events(request: Request) -> StreamingResponse:
        rt = _runtime(request)
        queue: asyncio.Queue[str] = asyncio.Queue(maxsize=100)
        rt.subscribers.add(queue)

        async def _event_generator() -> AsyncIterator[str]:
            try:
                yield "event: connected\ndata: {\"status\": \"connected\"}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        data = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"event: telemetry\ndata: {data}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
            finally:
                rt.subscribers.discard(queue)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/alerts")
    async def list_alerts(request: Request, limit: int = 50) -> list[dict[str, Any]]:
        rt = _runtime(request)
        return [a.model_dump(mode="json") for a in rt.storage.list_alerts(limit=max(1, min(limit, 200)))]

    @app.post("/api/alerts/{alert_id}/acknowledge")
    async def acknowledge_alert(alert_id: int, request: Request) -> dict[str, Any]:
        rt = _runtime(request)
        updated = rt.storage.acknowledge_alert(alert_id)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")
        return updated.model_dump(mode="json")

    @app.post("/api/alerts/webhook-sink")
    async def receive_webhook(payload: dict[str, Any], request: Request) -> dict[str, Any]:
        rt = _runtime(request)
        alert_id = payload.get("alert_id")
        delivery_id = rt.storage.record_webhook_delivery(
            alert_id=int(alert_id) if isinstance(alert_id, int) else None,
            received_at=datetime.now(timezone.utc),
            payload=payload,
        )
        return {"received": True, "delivery_id": delivery_id}

    @app.get("/api/alerts/webhook-deliveries")
    async def list_webhook_deliveries(request: Request, limit: int = 20) -> list[dict[str, Any]]:
        rt = _runtime(request)
        return rt.storage.list_webhook_deliveries(limit=max(1, min(limit, 100)))

    @app.post("/api/machines/{machine_id}/inject-fault")
    async def inject_fault(machine_id: str, body: FaultInjectionRequest, request: Request) -> dict[str, Any]:
        rt = _runtime(request)
        ok = rt.simulator.set_fault_mode(machine_id, body.mode)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Machine {machine_id} not found.")

        if body.mode == FaultMode.HEALTHY:
            rt.predictor.reset_machine(machine_id)

        # Immediately step 1 reading for this machine so the operator gets instant visual feedback.
        stepped = rt.simulator.next_reading_for(machine_id)
        if stepped is not None:
            payload, mode = stepped
            prediction, alert = await rt.process_telemetry(payload, fault_mode=mode.value)
            return {
                "machine_id": machine_id,
                "mode": mode.value,
                "prediction": prediction.model_dump(mode="json"),
                "alert": alert.model_dump(mode="json") if alert else None,
            }

        return {"machine_id": machine_id, "mode": body.mode.value}

    @app.patch("/api/config/threshold")
    async def update_threshold(body: ThresholdUpdateRequest, request: Request) -> dict[str, Any]:
        rt = _runtime(request)
        updated = rt.alert_service.set_threshold(body.threshold)
        await rt.broadcast_event({"type": "config", "threshold": updated})
        return {"alert_threshold": updated}

    @app.post("/api/stream/toggle")
    async def toggle_stream(request: Request) -> dict[str, Any]:
        rt = _runtime(request)
        rt.stream_paused = not rt.stream_paused
        await rt.broadcast_event({"type": "stream_status", "stream_paused": rt.stream_paused})
        return {"stream_paused": rt.stream_paused}

    return app


app = create_app()
