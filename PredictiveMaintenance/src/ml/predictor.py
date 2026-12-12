import json
from pathlib import Path
import threading
from typing import Any, Optional
import joblib
from src.ml.features import MachineStateBuffer, SENSOR_COLUMNS, SENSOR_METADATA
from src.schemas import PredictionResult, RiskDriver, SensorPayload


DEFAULT_FLEET: dict[str, dict[str, str]] = {
    "M-101": {"name": "CNC Milling Spindle #1", "location": "Machining Line A"},
    "M-102": {"name": "Centrifugal Compressor", "location": "Cooling Loop B"},
    "M-103": {"name": "Hydraulic Press 400T", "location": "Stamping Bay"},
    "M-104": {"name": "Gas Turbine Generator", "location": "Power Unit"},
    "M-105": {"name": "Conveyor Gearbox Drive", "location": "Assembly Line C"},
}


class FailurePredictor:
    """Thread-safe ML serving layer with sliding-window buffering, imputation, and drift scoring."""

    def __init__(self, model_path: str | Path, metrics_path: str | Path, window_size_override: Optional[int] = None) -> None:
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {self.model_path}. Run `python scripts/train_model.py` first."
            )

        artifact: dict[str, Any] = joblib.load(self.model_path)
        self.model_name: str = str(artifact["model_name"])
        self.pipeline = artifact["pipeline"]
        self.window_size: int = int(window_size_override or artifact.get("window_size", 10))
        self.baseline_stats: dict[str, dict[str, float]] = artifact["baseline_stats"]
        self.sensor_importances: dict[str, float] = artifact["sensor_importances"]
        self.trained_at_utc: str = str(artifact.get("trained_at_utc", ""))

        self._baseline_medians = {
            col: float(self.baseline_stats[col]["median"]) for col in SENSOR_COLUMNS
        }
        self._buffers: dict[str, MachineStateBuffer] = {}
        self._lock = threading.Lock()

        self.metrics: dict[str, Any] = {}
        if self.metrics_path.exists():
            self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))

    def predict(
        self,
        payload: SensorPayload,
        alert_threshold: float = 0.70,
        fault_mode: str = "healthy",
    ) -> PredictionResult:
        raw_sensors = {col: getattr(payload, col) for col in SENSOR_COLUMNS}

        with self._lock:
            buf = self._buffers.get(payload.machine_id)
            if buf is None:
                buf = MachineStateBuffer(
                    window_size=self.window_size,
                    baseline_medians=self._baseline_medians,
                )
                self._buffers[payload.machine_id] = buf

            computed = buf.push_and_featurize(raw_sensors)
            probs = self.pipeline.predict_proba(computed.features_df)
            failure_prob = round(float(probs[0, 1]), 4)

        z_scores: dict[str, float] = {}
        drifted_sensors: list[str] = []
        drivers: list[RiskDriver] = []

        for col in SENSOR_COLUMNS:
            value = computed.clean_sensors[col]
            mean = float(self.baseline_stats[col]["mean"])
            std = max(float(self.baseline_stats[col]["std"]), 1e-3)
            z = abs(value - mean) / std
            z_scores[col] = z
            if z >= 3.0:
                drifted_sensors.append(col)

            importance = float(self.sensor_importances.get(col, 1.0 / len(SENSOR_COLUMNS)))
            contribution = round(z * importance, 4)
            meta = SENSOR_METADATA[col]
            drivers.append(
                RiskDriver(
                    sensor=col,
                    label=str(meta["label"]),
                    value=round(value, 2),
                    unit=str(meta["unit"]),
                    z_score=round(z, 2),
                    contribution_score=contribution,
                )
            )

        drivers.sort(key=lambda d: d.contribution_score, reverse=True)
        drift_score = round(sum(z_scores.values()) / len(SENSOR_COLUMNS), 3)

        if failure_prob >= alert_threshold:
            status = "CRITICAL"
        elif failure_prob >= max(0.40, alert_threshold - 0.20) or len(drifted_sensors) >= 2:
            status = "WARNING"
        else:
            status = "HEALTHY"

        fleet_meta = DEFAULT_FLEET.get(
            payload.machine_id,
            {"name": payload.machine_name or payload.machine_id, "location": payload.location or "Plant Floor"},
        )

        return PredictionResult(
            machine_id=payload.machine_id,
            machine_name=payload.machine_name or fleet_meta["name"],
            location=payload.location or fleet_meta["location"],
            timestamp=payload.timestamp,
            failure_probability=failure_prob,
            predicted_failure_24h=failure_prob >= alert_threshold,
            status=status,
            drift_score=drift_score,
            drifted_sensors=drifted_sensors,
            imputed_sensors=computed.imputed_sensors,
            sensors={k: round(v, 2) for k, v in computed.clean_sensors.items()},
            top_drivers=drivers[:3],
            fault_mode=fault_mode,
        )

    def reset_machine(self, machine_id: str) -> None:
        with self._lock:
            if machine_id in self._buffers:
                self._buffers[machine_id].reset()
