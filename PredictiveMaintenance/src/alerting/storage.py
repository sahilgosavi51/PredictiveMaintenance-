from datetime import datetime
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Optional
from src.schemas import AlertRecord, RiskDriver


class AlertStorage:
    """SQLite-backed audit store for maintenance alerts and local webhook sink deliveries."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    machine_id TEXT NOT NULL,
                    machine_name TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    failure_probability REAL NOT NULL,
                    threshold REAL NOT NULL,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL,
                    message TEXT NOT NULL,
                    top_drivers_json TEXT NOT NULL,
                    webhook_status TEXT NOT NULL,
                    webhook_http_code INTEGER,
                    email_status TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS webhook_deliveries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id INTEGER,
                    received_at_utc TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def insert_alert(
        self,
        machine_id: str,
        machine_name: str,
        timestamp: datetime,
        failure_probability: float,
        threshold: float,
        severity: str,
        message: str,
        top_drivers: list[RiskDriver],
    ) -> AlertRecord:
        drivers_json = json.dumps([d.model_dump() for d in top_drivers])
        ts_iso = timestamp.isoformat()

        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO alerts (
                    machine_id, machine_name, timestamp_utc, failure_probability,
                    threshold, severity, status, message, top_drivers_json,
                    webhook_status, webhook_http_code, email_status
                )
                VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, 'pending', NULL, 'disabled');
                """,
                (
                    machine_id,
                    machine_name,
                    ts_iso,
                    failure_probability,
                    threshold,
                    severity,
                    message,
                    drivers_json,
                ),
            )
            alert_id = int(cursor.lastrowid)
            conn.commit()

        return AlertRecord(
            id=alert_id,
            machine_id=machine_id,
            machine_name=machine_name,
            timestamp=timestamp,
            failure_probability=failure_probability,
            threshold=threshold,
            severity=severity,
            status="OPEN",
            message=message,
            top_drivers=top_drivers,
            webhook_status="pending",
            webhook_http_code=None,
            email_status="disabled",
        )

    def update_delivery_status(
        self,
        alert_id: int,
        webhook_status: str,
        webhook_http_code: Optional[int],
        email_status: str,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE alerts
                SET webhook_status = ?, webhook_http_code = ?, email_status = ?
                WHERE id = ?;
                """,
                (webhook_status, webhook_http_code, email_status, alert_id),
            )
            conn.commit()

    def acknowledge_alert(self, alert_id: int) -> Optional[AlertRecord]:
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE alerts
                SET status = 'ACKNOWLEDGED'
                WHERE id = ?;
                """,
                (alert_id,),
            )
            conn.commit()
            if cursor.rowcount == 0:
                return None

            row = conn.execute("SELECT * FROM alerts WHERE id = ?;", (alert_id,)).fetchone()
            return self._row_to_alert(row) if row is not None else None

    def list_alerts(self, limit: int = 50) -> list[AlertRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM alerts
                ORDER BY id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_alert(row) for row in rows]

    def record_webhook_delivery(self, alert_id: Optional[int], received_at: datetime, payload: dict[str, Any]) -> int:
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO webhook_deliveries (alert_id, received_at_utc, payload_json)
                VALUES (?, ?, ?);
                """,
                (alert_id, received_at.isoformat(), json.dumps(payload)),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def list_webhook_deliveries(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, alert_id, received_at_utc, payload_json
                FROM webhook_deliveries
                ORDER BY id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()

        return [
            {
                "id": int(r["id"]),
                "alert_id": r["alert_id"],
                "received_at_utc": r["received_at_utc"],
                "payload": json.loads(r["payload_json"]),
            }
            for r in rows
        ]

    @staticmethod
    def _row_to_alert(row: sqlite3.Row) -> AlertRecord:
        drivers_raw = json.loads(row["top_drivers_json"])
        return AlertRecord(
            id=int(row["id"]),
            machine_id=str(row["machine_id"]),
            machine_name=str(row["machine_name"]),
            timestamp=datetime.fromisoformat(str(row["timestamp_utc"])),
            failure_probability=float(row["failure_probability"]),
            threshold=float(row["threshold"]),
            severity=str(row["severity"]),
            status=str(row["status"]),
            message=str(row["message"]),
            top_drivers=[RiskDriver(**d) for d in drivers_raw],
            webhook_status=str(row["webhook_status"]),
            webhook_http_code=row["webhook_http_code"],
            email_status=str(row["email_status"]),
        )
