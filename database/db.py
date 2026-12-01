from __future__ import annotations

import json
import math
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "sentinel.db"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


class SentinelDatabase:
    """Thread-safe SQLite store for telemetry, deterministic alerts, ML predictions, and system events."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=15.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
        self.init_schema()

    def _existing_columns(self, table_name: str) -> set[str]:
        rows = self._conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        return {str(r["name"]) for r in rows}

    def _ensure_column(self, table_name: str, column_name: str, col_def: str) -> None:
        if column_name not in self._existing_columns(table_name):
            self._conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {col_def}")

    def init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS sensor_readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    sequence_id INTEGER NOT NULL,
                    timestamp_ms INTEGER NOT NULL,
                    is_simulated INTEGER NOT NULL,
                    source_tag TEXT NOT NULL,
                    qnx_hostname TEXT NOT NULL,
                    qnx_release TEXT NOT NULL,
                    engine_temp_c REAL NOT NULL,
                    battery_voltage_v REAL NOT NULL,
                    vehicle_speed_kmh REAL NOT NULL,
                    oil_pressure_kpa REAL NOT NULL,
                    rpm REAL NOT NULL,
                    brake_temp_c REAL NOT NULL,
                    rule_safety_level TEXT NOT NULL,
                    rule_reason_mask INTEGER NOT NULL,
                    rule_fault_mask INTEGER NOT NULL DEFAULT 0,
                    rule_summary TEXT NOT NULL,
                    ipc_messages_processed INTEGER NOT NULL,
                    heartbeat_pulses INTEGER NOT NULL,
                    ipc_latency_us INTEGER NOT NULL,
                    safety_eval_us INTEGER NOT NULL DEFAULT 0,
                    ipc_roundtrip_us INTEGER NOT NULL DEFAULT 0,
                    provenance_mode TEXT NOT NULL DEFAULT 'simulated',
                    provenance_reason TEXT NOT NULL DEFAULT '',
                    uptime_sec INTEGER NOT NULL,
                    data_free_mb REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_readings_seq_ts
                    ON sensor_readings(sequence_id, timestamp_ms);

                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reading_id INTEGER,
                    created_at_utc TEXT NOT NULL,
                    timestamp_ms INTEGER NOT NULL,
                    severity TEXT NOT NULL,
                    alert_source TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    message TEXT NOT NULL,
                    is_simulated INTEGER NOT NULL,
                    FOREIGN KEY (reading_id) REFERENCES sensor_readings(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_alerts_severity_id
                    ON alerts(severity, id DESC);

                CREATE TABLE IF NOT EXISTS ml_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reading_id INTEGER,
                    created_at_utc TEXT NOT NULL,
                    timestamp_ms INTEGER NOT NULL,
                    anomaly_flag INTEGER NOT NULL,
                    anomaly_score REAL NOT NULL,
                    anomaly_explanation TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    risk_probability REAL NOT NULL,
                    predicted_class_confidence REAL NOT NULL DEFAULT 0.0,
                    selected_risk_model TEXT NOT NULL DEFAULT '',
                    risk_explanation TEXT NOT NULL,
                    top_contributing_features TEXT NOT NULL,
                    class_probabilities TEXT NOT NULL DEFAULT '{}',
                    top_risk_factors TEXT NOT NULL DEFAULT '[]',
                    ml_skipped INTEGER NOT NULL DEFAULT 0,
                    ml_skip_reason TEXT NOT NULL DEFAULT '',
                    model_version TEXT NOT NULL,
                    FOREIGN KEY (reading_id) REFERENCES sensor_readings(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_ml_pred_reading
                    ON ml_predictions(reading_id, id DESC);

                CREATE TABLE IF NOT EXISTS system_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    component TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    details TEXT NOT NULL
                );
                """
            )

            # Backward-compatible additive migrations for existing sentinel.db files
            self._ensure_column("sensor_readings", "rule_fault_mask", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column("sensor_readings", "safety_eval_us", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column("sensor_readings", "ipc_roundtrip_us", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column("sensor_readings", "provenance_mode", "TEXT NOT NULL DEFAULT 'simulated'")
            self._ensure_column("sensor_readings", "provenance_reason", "TEXT NOT NULL DEFAULT ''")

            self._ensure_column("ml_predictions", "predicted_class_confidence", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column("ml_predictions", "selected_risk_model", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column("ml_predictions", "class_probabilities", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column("ml_predictions", "top_risk_factors", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column("ml_predictions", "ml_skipped", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column("ml_predictions", "ml_skip_reason", "TEXT NOT NULL DEFAULT ''")

            self._conn.commit()

    def integrity_check(self) -> Tuple[bool, str]:
        with self._lock:
            row = self._conn.execute("PRAGMA quick_check").fetchone()
        result = str(row[0]) if row else "unknown"
        return (result.lower() == "ok"), result

    def backup(self, dest_path: Path | str) -> Path:
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._conn.commit()
            dst_conn = sqlite3.connect(str(dest))
            try:
                self._conn.backup(dst_conn)
            finally:
                dst_conn.close()
        return dest

    def log_system_event(self, component: str, event_type: str, details: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO system_events (created_at_utc, component, event_type, details)
                VALUES (?, ?, ?, ?)
                """,
                (utc_now_iso(), component, event_type, details),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def insert_telemetry(self, telemetry: Dict[str, Any]) -> int:
        now_utc = utc_now_iso()
        seq_id = _safe_int(telemetry.get("sequence_id", 0))
        ts_ms = _safe_int(telemetry.get("timestamp_ms", 0))
        is_sim = 1 if bool(telemetry.get("is_simulated", True)) else 0
        level = str(telemetry.get("rule_safety_level", "NORMAL")).upper()
        fault_mask = _safe_int(telemetry.get("rule_fault_mask", 0))
        summary = str(telemetry.get("rule_summary", "all_sensors_within_nominal_limits"))
        prov_mode = str(telemetry.get("provenance_mode", "simulated" if is_sim else "hardware"))
        prov_reason = str(telemetry.get("provenance_reason", ""))

        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO sensor_readings (
                    created_at_utc, sequence_id, timestamp_ms, is_simulated, source_tag,
                    qnx_hostname, qnx_release, engine_temp_c, battery_voltage_v,
                    vehicle_speed_kmh, oil_pressure_kpa, rpm, brake_temp_c,
                    rule_safety_level, rule_reason_mask, rule_fault_mask, rule_summary,
                    ipc_messages_processed, heartbeat_pulses, ipc_latency_us,
                    safety_eval_us, ipc_roundtrip_us, provenance_mode, provenance_reason,
                    uptime_sec, data_free_mb
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_utc,
                    seq_id,
                    ts_ms,
                    is_sim,
                    str(telemetry.get("source_tag", "unknown")),
                    str(telemetry.get("hostname", "qnx-sentinel")),
                    str(telemetry.get("qnx_release", "8.0.0")),
                    _safe_float(telemetry.get("engine_temp_c", 0.0)),
                    _safe_float(telemetry.get("battery_voltage_v", 0.0)),
                    _safe_float(telemetry.get("vehicle_speed_kmh", 0.0)),
                    _safe_float(telemetry.get("oil_pressure_kpa", 0.0)),
                    _safe_float(telemetry.get("rpm", 0.0)),
                    _safe_float(telemetry.get("brake_temp_c", 0.0)),
                    level,
                    _safe_int(telemetry.get("rule_reason_mask", 0)),
                    fault_mask,
                    summary,
                    _safe_int(telemetry.get("ipc_messages_processed", 0)),
                    _safe_int(telemetry.get("heartbeat_pulses", 0)),
                    _safe_int(telemetry.get("ipc_latency_us", 0)),
                    _safe_int(telemetry.get("safety_eval_us", 0)),
                    _safe_int(telemetry.get("ipc_roundtrip_us", 0)),
                    prov_mode,
                    prov_reason,
                    _safe_int(telemetry.get("uptime_sec", 0)),
                    _safe_float(telemetry.get("data_free_mb", 0.0)),
                ),
            )
            reading_id = int(cur.lastrowid)

            if level in ("WARNING", "CRITICAL"):
                self._conn.execute(
                    """
                    INSERT INTO alerts (
                        reading_id, created_at_utc, timestamp_ms, severity,
                        alert_source, reason_code, message, is_simulated
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        reading_id,
                        now_utc,
                        ts_ms,
                        level,
                        "qnx_rule_engine",
                        summary,
                        f"Deterministic QNX safety rule triggered: {summary}",
                        is_sim,
                    ),
                )
            elif level == "SENSOR_FAULT" or fault_mask != 0:
                self._conn.execute(
                    """
                    INSERT INTO alerts (
                        reading_id, created_at_utc, timestamp_ms, severity,
                        alert_source, reason_code, message, is_simulated
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        reading_id,
                        now_utc,
                        ts_ms,
                        "SENSOR_FAULT",
                        "qnx_sensor_validation",
                        summary,
                        f"Deterministic QNX sensor fault detected (mask={fault_mask}): {summary}",
                        is_sim,
                    ),
                )

            if prov_mode == "provenance_mismatch":
                self._conn.execute(
                    """
                    INSERT INTO alerts (
                        reading_id, created_at_utc, timestamp_ms, severity,
                        alert_source, reason_code, message, is_simulated
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        reading_id,
                        now_utc,
                        ts_ms,
                        "WARNING",
                        "qnx_provenance_guard",
                        "provenance_mismatch",
                        f"Telemetry provenance verification failed: {prov_reason or prov_mode}",
                        is_sim,
                    ),
                )

            self._conn.commit()
            return reading_id

    def insert_alert(
        self,
        *,
        reading_id: Optional[int],
        timestamp_ms: int,
        severity: str,
        alert_source: str,
        reason_code: str,
        message: str,
        is_simulated: bool = True,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO alerts (
                    reading_id, created_at_utc, timestamp_ms, severity,
                    alert_source, reason_code, message, is_simulated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    reading_id,
                    utc_now_iso(),
                    _safe_int(timestamp_ms),
                    severity.upper(),
                    alert_source,
                    reason_code,
                    message,
                    1 if is_simulated else 0,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def insert_ml_prediction(
        self,
        *,
        reading_id: Optional[int],
        timestamp_ms: int,
        anomaly_flag: bool,
        anomaly_score: float,
        anomaly_explanation: str,
        risk_level: str,
        risk_probability: float,
        risk_explanation: str,
        top_contributing_features: List[Dict[str, Any]],
        model_version: str,
        predicted_class_confidence: float = 0.0,
        selected_risk_model: str = "",
        class_probabilities: Optional[Dict[str, float]] = None,
        top_risk_factors: Optional[List[Dict[str, Any]]] = None,
        ml_skipped: bool = False,
        ml_skip_reason: str = "",
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO ml_predictions (
                    reading_id, created_at_utc, timestamp_ms, anomaly_flag,
                    anomaly_score, anomaly_explanation, risk_level,
                    risk_probability, predicted_class_confidence, selected_risk_model,
                    risk_explanation, top_contributing_features, class_probabilities,
                    top_risk_factors, ml_skipped, ml_skip_reason, model_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    reading_id,
                    utc_now_iso(),
                    _safe_int(timestamp_ms),
                    1 if anomaly_flag else 0,
                    _safe_float(anomaly_score),
                    anomaly_explanation,
                    risk_level,
                    _safe_float(risk_probability),
                    _safe_float(predicted_class_confidence),
                    str(selected_risk_model or ""),
                    risk_explanation,
                    json.dumps(top_contributing_features or []),
                    json.dumps(class_probabilities or {}),
                    json.dumps(top_risk_factors or []),
                    1 if ml_skipped else 0,
                    str(ml_skip_reason or ""),
                    model_version,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_recent_readings(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sensor_readings ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_recent_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM alerts ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_predictions(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM ml_predictions ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            for json_col, fallback in (
                ("top_contributing_features", []),
                ("class_probabilities", {}),
                ("top_risk_factors", []),
            ):
                try:
                    item[json_col] = json.loads(item.get(json_col) or json.dumps(fallback))
                except Exception:
                    item[json_col] = fallback
            out.append(item)
        return out

    def get_summary_stats(self) -> Dict[str, Any]:
        with self._lock:
            readings_count = self._conn.execute("SELECT COUNT(*) FROM sensor_readings").fetchone()[0]
            simulated_count = self._conn.execute(
                "SELECT COUNT(*) FROM sensor_readings WHERE is_simulated = 1"
            ).fetchone()[0]
            non_simulated_count = self._conn.execute(
                "SELECT COUNT(*) FROM sensor_readings WHERE is_simulated = 0"
            ).fetchone()[0]
            alerts_count = self._conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
            critical_count = self._conn.execute(
                "SELECT COUNT(*) FROM alerts WHERE severity = 'CRITICAL'"
            ).fetchone()[0]
            warning_count = self._conn.execute(
                "SELECT COUNT(*) FROM alerts WHERE severity = 'WARNING'"
            ).fetchone()[0]
            fault_count = self._conn.execute(
                "SELECT COUNT(*) FROM alerts WHERE severity = 'SENSOR_FAULT'"
            ).fetchone()[0]
            prov_mismatch_count = self._conn.execute(
                "SELECT COUNT(*) FROM alerts WHERE reason_code = 'provenance_mismatch'"
            ).fetchone()[0]
            ml_count = self._conn.execute("SELECT COUNT(*) FROM ml_predictions").fetchone()[0]
            latest_row = self._conn.execute(
                "SELECT * FROM sensor_readings ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return {
            "total_readings": int(readings_count),
            "simulated_readings": int(simulated_count),
            "non_simulated_readings": int(non_simulated_count),
            "total_alerts": int(alerts_count),
            "critical_alerts": int(critical_count),
            "warning_alerts": int(warning_count),
            "sensor_fault_alerts": int(fault_count),
            "provenance_mismatch_alerts": int(prov_mismatch_count),
            "total_ml_predictions": int(ml_count),
            "latest_reading": dict(latest_row) if latest_row else None,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
