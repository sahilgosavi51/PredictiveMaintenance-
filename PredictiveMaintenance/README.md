# Predictive Maintenance Dashboard with Real-Time Alerts

An end-to-end industrial predictive maintenance system combining live multi-sensor streaming (built-in simulator + Apache Kafka support), a scikit-learn binary classifier predicting failure within a 24-hour window, an interactive real-time web dashboard, configurable threshold alerting (webhook + optional SMTP email), and Docker containerization.

## Key Features
- **7 Streaming Sensor Metrics**: `temperature_c`, `vibration_mm_s`, `pressure_bar`, `rpm`, `current_amps`, `acoustic_db`, and `oil_viscosity_cst` across a 5-machine industrial fleet.
- **Train-Serving Parity & Data Resilience**: Shared `src/ml/features.py` computes sliding-window statistics (`current`, `roll_mean`, `roll_std`, `delta`), forward-fills missing sensor packets (`NaN`), and tracks per-sensor z-score drift against healthy baselines.
- **Binary Failure Classification (24h Window)**: Trains and compares `RandomForestClassifier` and `HistGradientBoostingClassifier` using `GroupShuffleSplit` by trajectory (`run_id`) to prevent data leakage.
- **Interactive Real-Time Dashboard**: Served by FastAPI with Server-Sent Events (`/api/stream`), live HTML5 Canvas charts, per-machine fault/drift/missing-data injection controls, live threshold adjustment, and an integrated webhook payload inspector.
- **Automated Alerting & Deduplication**: Triggers alerts when failure probability exceeds the threshold (default `0.70`), enforces per-machine cooldowns, persists audit logs in SQLite, dispatches HTTP POST webhooks (with retry), and supports optional SMTP email delivery.
- **Dockerized Deployment**: Includes `Dockerfile.api`, `Dockerfile.stream`, `docker-compose.yml` (with an optional `--profile kafka` Apache Kafka pipeline), and [RUNBOOK.md](RUNBOOK.md).

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/generate_dataset.py
python scripts/train_model.py

uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` to view the dashboard, or see [RUNBOOK.md](RUNBOOK.md) for Docker & Kafka deployment instructions.
