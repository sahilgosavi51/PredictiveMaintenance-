from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
import random
from typing import Optional
from src.ml.predictor import DEFAULT_FLEET
from src.schemas import FaultMode, SensorPayload


@dataclass
class MachineSimState:
    machine_id: str
    name: str
    location: str
    mode: FaultMode = FaultMode.HEALTHY
    step: int = 0
    fault_progress: float = 0.0
    offsets: dict[str, float] = field(default_factory=dict)


class TelemetrySimulator:
    """Realistic multi-machine sensor stream generator supporting fault, drift, and missing-data scenarios."""

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)
        self._machines: dict[str, MachineSimState] = {}

        for machine_id, meta in DEFAULT_FLEET.items():
            self._machines[machine_id] = MachineSimState(
                machine_id=machine_id,
                name=meta["name"],
                location=meta["location"],
                offsets={
                    "temperature_c": self._rng.uniform(-1.2, 1.2),
                    "vibration_mm_s": self._rng.uniform(-0.1, 0.1),
                    "pressure_bar": self._rng.uniform(-1.0, 1.0),
                    "rpm": self._rng.uniform(-10.0, 10.0),
                    "current_amps": self._rng.uniform(-0.5, 0.5),
                    "acoustic_db": self._rng.uniform(-0.8, 0.8),
                    "oil_viscosity_cst": self._rng.uniform(-0.4, 0.4),
                },
            )

    def get_mode(self, machine_id: str) -> FaultMode:
        state = self._machines.get(machine_id)
        return state.mode if state else FaultMode.HEALTHY

    def set_fault_mode(self, machine_id: str, mode: FaultMode) -> bool:
        state = self._machines.get(machine_id)
        if state is None:
            return False
        state.mode = mode
        if mode == FaultMode.HEALTHY:
            state.fault_progress = 0.0
        elif mode == FaultMode.DEGRADATION:
            state.fault_progress = max(state.fault_progress, 0.45)
        return True

    def next_batch(self) -> list[tuple[SensorPayload, FaultMode]]:
        now = datetime.now(timezone.utc)
        batch: list[tuple[SensorPayload, FaultMode]] = []

        for machine_id in sorted(self._machines):
            state = self._machines[machine_id]
            state.step += 1
            payload = self._generate_reading(state, now)
            batch.append((payload, state.mode))

        return batch

    def next_reading_for(self, machine_id: str) -> Optional[tuple[SensorPayload, FaultMode]]:
        state = self._machines.get(machine_id)
        if state is None:
            return None
        state.step += 1
        return (self._generate_reading(state, datetime.now(timezone.utc)), state.mode)

    def _generate_reading(self, state: MachineSimState, timestamp: datetime) -> SensorPayload:
        wave = math.sin(state.step / 8.0)

        temp = 66.0 + state.offsets["temperature_c"] + 1.0 * wave + self._rng.gauss(0.0, 0.9)
        vib = 1.85 + state.offsets["vibration_mm_s"] + self._rng.gauss(0.0, 0.14)
        press = 102.0 + state.offsets["pressure_bar"] + self._rng.gauss(0.0, 1.1)
        rpm = 1500.0 + state.offsets["rpm"] + self._rng.gauss(0.0, 11.0)
        curr = 21.0 + state.offsets["current_amps"] + 0.3 * wave + self._rng.gauss(0.0, 0.55)
        acoust = 62.5 + state.offsets["acoustic_db"] + self._rng.gauss(0.0, 1.1)
        oil = 46.0 + state.offsets["oil_viscosity_cst"] + self._rng.gauss(0.0, 0.45)

        if state.mode == FaultMode.DEGRADATION:
            state.fault_progress = min(1.0, state.fault_progress + 0.14)
            sev = state.fault_progress ** 1.15
            temp += 26.0 * sev
            vib += 5.4 * sev
            press -= 18.0 * sev
            rpm -= 85.0 * sev
            curr += 11.5 * sev
            acoust += 21.0 * sev
            oil -= 11.5 * sev
        elif state.mode == FaultMode.DRIFT:
            # Simulates calibration drift on temperature and pressure sensors without acute mechanical failure.
            temp += 12.5
            press += 11.0
            acoust += 6.5

        sensors: dict[str, Optional[float]] = {
            "temperature_c": round(max(10.0, temp), 2),
            "vibration_mm_s": round(max(0.1, vib), 2),
            "pressure_bar": round(max(20.0, press), 2),
            "rpm": round(max(300.0, rpm), 1),
            "current_amps": round(max(2.0, curr), 2),
            "acoustic_db": round(max(30.0, acoust), 2),
            "oil_viscosity_cst": round(max(12.0, oil), 2),
        }

        if state.mode == FaultMode.MISSING_SENSORS:
            # Deliberately drop two sensor channels to demonstrate missing-data imputation.
            sensors["vibration_mm_s"] = None
            sensors["oil_viscosity_cst"] = None
        elif self._rng.random() < 0.04:
            # Occasional organic packet drop (~4%) in normal operation.
            dropped_key = self._rng.choice(list(sensors.keys()))
            sensors[dropped_key] = None

        return SensorPayload(
            machine_id=state.machine_id,
            machine_name=state.name,
            location=state.location,
            timestamp=timestamp,
            **sensors,
        )
