from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class FaultMode(str, Enum):
    HEALTHY = "healthy"
    DEGRADATION = "degradation"
    DRIFT = "drift"
    MISSING_SENSORS = "missing_sensors"


class SensorPayload(BaseModel):
    machine_id: str = Field(..., examples=["M-101"])
    machine_name: Optional[str] = Field(default=None, examples=["CNC Milling Spindle #1"])
    location: Optional[str] = Field(default=None, examples=["Machining Line A"])
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    temperature_c: Optional[float] = Field(default=None, ge=-50.0, le=300.0)
    vibration_mm_s: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    pressure_bar: Optional[float] = Field(default=None, ge=0.0, le=500.0)
    rpm: Optional[float] = Field(default=None, ge=0.0, le=20000.0)
    current_amps: Optional[float] = Field(default=None, ge=0.0, le=500.0)
    acoustic_db: Optional[float] = Field(default=None, ge=0.0, le=180.0)
    oil_viscosity_cst: Optional[float] = Field(default=None, ge=0.0, le=200.0)


class RiskDriver(BaseModel):
    sensor: str
    label: str
    value: float
    unit: str
    z_score: float
    contribution_score: float


class PredictionResult(BaseModel):
    machine_id: str
    machine_name: str
    location: str
    timestamp: datetime
    failure_probability: float
    predicted_failure_24h: bool
    status: str  # HEALTHY | WARNING | CRITICAL
    drift_score: float
    drifted_sensors: list[str]
    imputed_sensors: list[str]
    sensors: dict[str, float]
    top_drivers: list[RiskDriver]
    fault_mode: str = "healthy"


class AlertRecord(BaseModel):
    id: int
    machine_id: str
    machine_name: str
    timestamp: datetime
    failure_probability: float
    threshold: float
    severity: str
    status: str  # OPEN | ACKNOWLEDGED
    message: str
    top_drivers: list[RiskDriver]
    webhook_status: str
    webhook_http_code: Optional[int] = None
    email_status: str = "disabled"


class FaultInjectionRequest(BaseModel):
    mode: FaultMode


class ThresholdUpdateRequest(BaseModel):
    threshold: float = Field(..., ge=0.10, le=0.99)
