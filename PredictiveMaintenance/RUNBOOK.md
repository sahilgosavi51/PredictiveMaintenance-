# Deployment & Operations Runbook

## 1. Architecture Overview

```text
+--------------------------+       +-------------------------+       +------------------------+
| Telemetry Stream         |       | FastAPI Inference & UI  |       | Alert & Audit Sink     |
| - Simulated (default)    | ----> | - Sliding Window (N=10) | ----> | - SQLite WAL Storage   |
| - OR Apache Kafka        |       | - Imputation + Drift Z  |       | - Webhook HTTP POST    |
|   (kafka_worker.py)      |       | - RF / HistGB Classifier|       | - Optional SMTP Email  |
+--------------------------+       +------------+------------+       +------------------------+
                                                |
                                                v (SSE /api/stream)
                                   +-------------------------+
                                   | Real-Time Web Dashboard |
                                   | (Fleet, Canvas, Alerts) |
                                   +-------------------------+
```

---

## 2. Local Development Run

### Prerequisites
- Python 3.11+

### Setup & Model Training
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate labeled historical dataset (with missing values and failure archetypes)
python scripts/generate_dataset.py

# 2. Train & evaluate RandomForest vs HistGradientBoosting (GroupShuffleSplit by run_id)
python scripts/train_model.py
```

### Start the Dashboard & API
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
Open **`http://localhost:8000`** in your browser.

### Run Automated Tests
```bash
pytest -v
```

---

## 3. Docker Container Deployment

### Mode A: Standalone Real-Time Simulator + Model Server (Default)
```bash
cp .env.example .env
docker compose up --build -d
```
Verify container health:
```bash
docker compose ps
curl -s http://localhost:8000/health
```

### Mode B: Apache Kafka Streaming Pipeline (`kafka` Profile)
Starts Apache Kafka (KRaft mode), the Kafka telemetry producer, the Kafka consumer forwarding events to `/api/telemetry`, and the FastAPI model serving container:
```bash
STREAM_MODE=kafka docker compose --profile kafka up --build -d
```
Inspect Kafka consumer logs:
```bash
docker compose logs -f kafka-producer kafka-consumer api
```
Tear down containers (add `-v` to wipe persisted SQLite/artifact volumes):
```bash
docker compose --profile kafka down
```

---

## 4. Configuration Reference

| Variable | Default | Purpose |
| --- | --- | --- |
| `STREAM_MODE` | `simulated` | `simulated` for built-in async generator; `kafka` when using external/Docker Kafka consumer |
| `STREAM_INTERVAL_SECONDS` | `1.5` | Emission interval per fleet batch |
| `ALERT_THRESHOLD` | `0.70` | Failure probability threshold triggering alerts |
| `ALERT_COOLDOWN_SECONDS` | `30` | Minimum interval between repeated alerts for the same machine |
| `ALERT_WEBHOOK_URL` | `http://127.0.0.1:8000/api/alerts/webhook-sink` | Target HTTP POST endpoint (Slack, PagerDuty, or built-in sink) |
| `SMTP_HOST`, `ALERT_EMAIL_TO` | *(empty)* | Optional SMTP server and recipient for email alerting |
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:9092` | Kafka broker address (`kafka:9092` inside Docker network) |
| `KAFKA_TOPIC` | `equipment-telemetry` | Kafka topic name |

---

## 5. Production Operations Procedures

### Triggering & Verifying an Alert End-to-End
1. Open `http://localhost:8000`.
2. On any machine card (e.g., `M-101`), click **Simulate Failure**.
3. Over the next several stream intervals, failure probability rises past `0.70`.
4. Verify:
   - Machine badge switches to `CRITICAL`.
   - New row appears in **Alert History** with `webhook_status = delivered (200)`.
   - Full JSON payload appears under **Webhook Sink Payloads** (or at your external Slack/webhook URL).
5. Click **Acknowledge** to mark the incident handled, or **Reset** on the machine card to restore nominal operation.

### Retraining the Model on New Historical Data
1. Place updated labeled CSV data at `data/historical_telemetry.csv` (preserving `run_id`, `cycle`, `failure_within_24h`, and the 7 sensor columns).
2. Run `python scripts/train_model.py`.
3. Inspect `artifacts/model_metrics.json` to verify PR-AUC, ROC-AUC, and threshold `0.70` precision/recall before rolling out.
4. Restart the `api` container (`docker compose restart api`) to load the updated `artifacts/model.joblib`.

### Troubleshooting
- **Model file missing on startup**: Run `python scripts/generate_dataset.py && python scripts/train_model.py`.
- **Webhook status shows `failed`**: Ensure `ALERT_WEBHOOK_URL` is reachable from inside the API container (note: external host URLs should not use `127.0.0.1` unless targeting the built-in sink inside the same container).
- **High drift warnings without mechanical failure**: Inspect `drifted_sensors` in `/api/snapshot` and recalibrate the affected sensor hardware.
