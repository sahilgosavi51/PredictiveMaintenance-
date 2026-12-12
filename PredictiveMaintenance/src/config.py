from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=("settings_",),
    )

    app_name: str = "Predictive Maintenance & Real-Time Alerting"
    stream_mode: str = Field(default="simulated", description="simulated | kafka")
    stream_interval_seconds: float = Field(default=1.5, ge=0.2, le=60.0)

    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic: str = "equipment-telemetry"
    kafka_group_id: str = "predictive-maintenance-consumer"

    model_path: str = str(BASE_DIR / "artifacts" / "model.joblib")
    metrics_path: str = str(BASE_DIR / "artifacts" / "model_metrics.json")
    sqlite_db_path: str = str(BASE_DIR / "data" / "maintenance.db")
    rolling_window_size: int = Field(default=10, ge=3, le=100)

    alert_threshold: float = Field(default=0.70, ge=0.10, le=0.99)
    alert_cooldown_seconds: int = Field(default=30, ge=5, le=3600)
    alert_webhook_url: str = "http://127.0.0.1:8000/api/alerts/webhook-sink"

    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_use_tls: bool = True
    alert_email_from: str = "alerts@predictive-maint.local"
    alert_email_to: str = ""


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
