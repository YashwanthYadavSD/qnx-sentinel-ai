from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.qnx_collector import QnxTelemetryCollector
from database.db import DEFAULT_DB_PATH, SentinelDatabase, utc_now_iso
from ml_engine.predictor import SentinelMLEngine
from sensor_simulator.scenarios import SCENARIO_MODES, VehicleSensorSimulator
from sensor_simulator.simulator import TcpJsonlClient

DASHBOARD_DIR = ROOT_DIR / "dashboard"
REPORTS_DIR = ROOT_DIR / "ml_engine" / "reports"
I18N_DIR = ROOT_DIR / "i18n"

QNX_HOST = os.getenv("SENTINEL_QNX_HOST", "192.168.56.102")
QNX_TELEMETRY_PORT = int(os.getenv("SENTINEL_QNX_TELEMETRY_PORT", "9100"))
QNX_INGEST_PORT = int(os.getenv("SENTINEL_QNX_INGEST_PORT", "9101"))
TELEMETRY_MODE = os.getenv("SENTINEL_TELEMETRY_MODE", "simulator").strip().lower() or "simulator"
DB_PATH_ENV = os.getenv("SENTINEL_DB_PATH", "").strip()
DB_PATH = Path(DB_PATH_ENV) if DB_PATH_ENV else DEFAULT_DB_PATH


class SimulatorRequest(BaseModel):
    mode: str = "mixed_cycle"
    interval: float = 1.0


class ManagedSimulatorController:
    """Controls simulated vehicle telemetry streaming into the QNX VM (:9101)."""

    def __init__(self, host: str = QNX_HOST, port: int = QNX_INGEST_PORT) -> None:
        self.host = host
        self.port = port
        self._lock = threading.Lock()
        self._sim = VehicleSensorSimulator(mode="mixed_cycle", seed=42)
        self._running = False
        self._interval = 1.0
        self._sent_count = 0
        self._last_delivered = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "mode": self._sim.mode,
                "interval_sec": self._interval,
                "samples_sent": self._sent_count,
                "last_delivered_to_qnx": self._last_delivered,
                "target": f"{self.host}:{self.port}",
                "available_modes": list(SCENARIO_MODES),
                "telemetry_mode": TELEMETRY_MODE,
            }

    def set_mode(self, mode: str) -> Dict[str, Any]:
        if mode not in SCENARIO_MODES:
            raise ValueError(f"Unsupported scenario mode: {mode}")
        with self._lock:
            self._sim.set_mode(mode)
        return self.status()

    def start(self, mode: Optional[str] = None, interval: float = 1.0) -> Dict[str, Any]:
        with self._lock:
            if mode is not None:
                if mode not in SCENARIO_MODES:
                    raise ValueError(f"Unsupported scenario mode: {mode}")
                self._sim.set_mode(mode)
            self._interval = max(0.25, min(10.0, float(interval)))
            if self._running and self._thread is not None and self._thread.is_alive():
                return {
                    "running": self._running,
                    "mode": self._sim.mode,
                    "interval_sec": self._interval,
                    "samples_sent": self._sent_count,
                    "last_delivered_to_qnx": self._last_delivered,
                    "target": f"{self.host}:{self.port}",
                    "available_modes": list(SCENARIO_MODES),
                    "telemetry_mode": TELEMETRY_MODE,
                }
            self._stop_event.clear()
            self._running = True
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
        return self.status()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        with self._lock:
            self._running = False
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        return self.status()

    def _run_loop(self) -> None:
        client = TcpJsonlClient(self.host, self.port, timeout=2.0)
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    sample = self._sim.next_sample()
                    interval = self._interval
                delivered = client.send_record(sample)
                with self._lock:
                    self._sent_count += 1
                    self._last_delivered = delivered
                self._stop_event.wait(interval)
        finally:
            client.close()
            with self._lock:
                self._running = False


class LiveHub:
    """Bridges QNX collector thread -> ML Engine -> SQLite -> WebSocket clients."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db = SentinelDatabase(db_path)
        self.ml_engine = SentinelMLEngine()
        self.simulator = ManagedSimulatorController()
        self.collector: Optional[QnxTelemetryCollector] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.clients: Set[WebSocket] = set()
        self._clients_lock = threading.Lock()
        self.latest_envelope: Optional[Dict[str, Any]] = None
        self._state_lock = threading.Lock()
        self.db_integrity: Dict[str, Any] = {"ok": True, "detail": "pending"}

    def run_startup_checks(self) -> None:
        ok, detail = self.db.integrity_check()
        self.db_integrity = {"ok": ok, "detail": detail}
        if not ok:
            self.db.log_system_event("database", "integrity_warning", f"SQLite quick_check: {detail}")

    def attach_collector(self) -> None:
        self.collector = QnxTelemetryCollector(
            db=self.db,
            host=QNX_HOST,
            port=QNX_TELEMETRY_PORT,
            on_reading=self.on_qnx_reading,
        )
        self.collector.start_background()

    def shutdown(self) -> None:
        self.simulator.stop()
        if self.collector is not None:
            self.collector.stop()
        self.db.close()

    @staticmethod
    def _ml_error_fallback(reason: str) -> Dict[str, Any]:
        return {
            "anomaly_flag": False,
            "anomaly_score": 0.0,
            "anomaly_explanation": f"ML analysis skipped ({reason}).",
            "top_contributing_features": [],
            "risk_level": "Unknown",
            "risk_probability": 0.0,
            "predicted_class_confidence": 0.0,
            "class_probabilities": {},
            "risk_explanation": f"Predictive risk unavailable ({reason}); deterministic QNX safety monitor active.",
            "top_risk_factors": [],
            "model_version": "unavailable",
            "selected_risk_model": "",
            "ml_skipped": True,
            "ml_skip_reason": reason,
        }

    def on_qnx_reading(self, packet: Dict[str, Any], reading_id: int) -> None:
        ts_ms = int(packet.get("timestamp_ms", 0))
        qnx_level = str(packet.get("rule_safety_level", "NORMAL")).upper()
        try:
            fault_mask = int(packet.get("rule_fault_mask", 0) or 0)
        except (TypeError, ValueError):
            fault_mask = 0
        is_sensor_fault = (qnx_level == "SENSOR_FAULT") or (fault_mask != 0)

        try:
            ml_out = self.ml_engine.analyze(packet)
        except Exception as exc:
            self.db.log_system_event("ml_engine", "inference_error", str(exc))
            ml_out = self._ml_error_fallback("ml_inference_error")

        if is_sensor_fault and not ml_out.get("ml_skipped", False):
            ml_out = dict(ml_out)
            ml_out["anomaly_flag"] = False
            ml_out["anomaly_score"] = 0.0
            ml_out["risk_level"] = "Unknown"
            ml_out["risk_probability"] = 0.0
            ml_out["predicted_class_confidence"] = 0.0
            ml_out["class_probabilities"] = {}
            ml_out["top_contributing_features"] = []
            ml_out["top_risk_factors"] = []
            ml_out["ml_skipped"] = True
            ml_out["ml_skip_reason"] = "qnx_sensor_fault"
            ml_out["anomaly_explanation"] = "ML skipped because QNX reported SENSOR_FAULT."
            ml_out["risk_explanation"] = "ML risk bypassed on SENSOR_FAULT; inspect faulty sensor wiring/calibration."

        ml_skipped = bool(ml_out.get("ml_skipped", False) or is_sensor_fault)

        # Stage 2 persistence: only persist valid ML inferences; keep faulted/skipped frames out of ML history
        if not ml_skipped:
            self.db.insert_ml_prediction(
                reading_id=reading_id,
                timestamp_ms=ts_ms,
                anomaly_flag=bool(ml_out.get("anomaly_flag", False)),
                anomaly_score=float(ml_out.get("anomaly_score", 0.0)),
                anomaly_explanation=str(ml_out.get("anomaly_explanation", "")),
                risk_level=str(ml_out.get("risk_level", "Low")),
                risk_probability=float(ml_out.get("risk_probability", 0.0)),
                predicted_class_confidence=float(ml_out.get("predicted_class_confidence", 0.0)),
                selected_risk_model=str(ml_out.get("selected_risk_model", "")),
                risk_explanation=str(ml_out.get("risk_explanation", "")),
                top_contributing_features=list(ml_out.get("top_contributing_features", [])),
                class_probabilities=dict(ml_out.get("class_probabilities", {})),
                top_risk_factors=list(ml_out.get("top_risk_factors", [])),
                ml_skipped=False,
                ml_skip_reason="",
                model_version=str(ml_out.get("model_version", "unknown")),
            )

            # Log advisory ML alert only when QNX rule engine is NORMAL and ML ran cleanly
            if qnx_level == "NORMAL" and (
                bool(ml_out.get("anomaly_flag", False)) or ml_out.get("risk_level") in ("High", "Critical")
            ):
                self.db.insert_alert(
                    reading_id=reading_id,
                    timestamp_ms=ts_ms,
                    severity="WARNING",
                    alert_source="ml_predictive",
                    reason_code="ml_early_anomaly",
                    message=str(ml_out.get("anomaly_explanation", "")),
                    is_simulated=bool(packet.get("is_simulated", True)),
                )

        envelope = {
            "type": "telemetry_update",
            "reading_id": reading_id,
            "telemetry": packet,
            "ml": ml_out,
            "qnx_connected": self.collector.connected if self.collector else False,
            "telemetry_mode": TELEMETRY_MODE,
            "simulator": self.simulator.status(),
            "stats": self.db.get_summary_stats(),
        }
        with self._state_lock:
            self.latest_envelope = envelope

        if self.loop is not None and not self.loop.is_closed():
            asyncio.run_coroutine_threadsafe(self.broadcast(envelope), self.loop)

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        with self._clients_lock:
            snapshot = list(self.clients)
        if not snapshot:
            return
        text = json.dumps(payload)
        dead: List[WebSocket] = []
        for ws in snapshot:
            try:
                await asyncio.wait_for(ws.send_text(text), timeout=1.5)
            except Exception:
                dead.append(ws)
        if dead:
            with self._clients_lock:
                for ws in dead:
                    self.clients.discard(ws)


hub = LiveHub()


@asynccontextmanager
async def lifespan(_: FastAPI):
    hub.loop = asyncio.get_running_loop()
    hub.run_startup_checks()
    hub.attach_collector()
    yield
    hub.shutdown()


app = FastAPI(title="QNX Sentinel AI", version="1.0.0", lifespan=lifespan)

if DASHBOARD_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="static")


def _load_json_report(filename: str) -> Dict[str, Any]:
    path = REPORTS_DIR / filename
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/")
def serve_dashboard() -> FileResponse:
    index_file = DASHBOARD_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI files not found.")
    return FileResponse(index_file)


@app.get("/api/health")
def get_health() -> Dict[str, Any]:
    col = hub.collector
    return {
        "status": "ok" if hub.db_integrity.get("ok", True) else "degraded",
        "server_time_utc": utc_now_iso(),
        "telemetry_mode": TELEMETRY_MODE,
        "db_integrity": hub.db_integrity,
        "qnx_core": {
            "host": QNX_HOST,
            "telemetry_port": QNX_TELEMETRY_PORT,
            "ingest_port": QNX_INGEST_PORT,
            "connected": col.connected if col else False,
            "packets_received": col.packets_received if col else 0,
            "messages_persisted": col.messages_persisted if col else 0,
            "malformed_lines": col.malformed_lines if col else 0,
            "callback_errors": col.callback_errors if col else 0,
            "last_error": col.last_error if col else None,
            "last_callback_error": col.last_callback_error if col else None,
            "health": col.last_qnx_health if col else None,
        },
        "simulator": hub.simulator.status(),
    }


@app.get("/api/overview")
def get_overview() -> Dict[str, Any]:
    col = hub.collector
    stats = hub.db.get_summary_stats()
    recent_preds = hub.db.get_recent_predictions(1)
    latest_ml = recent_preds[0] if recent_preds else None
    return {
        "stats": stats,
        "latest_reading": stats.get("latest_reading"),
        "latest_ml": latest_ml,
        "telemetry_mode": TELEMETRY_MODE,
        "qnx_core": {
            "connected": col.connected if col else False,
            "last_error": col.last_error if col else None,
            "health": col.last_qnx_health if col else None,
        },
        "simulator": hub.simulator.status(),
        "ml_metrics": {
            "anomaly": _load_json_report("anomaly_metrics.json"),
            "risk": _load_json_report("risk_metrics.json"),
        },
    }


@app.get("/api/readings")
def get_readings(limit: int = Query(default=100, ge=1, le=500)) -> Dict[str, Any]:
    return {"readings": hub.db.get_recent_readings(limit=limit)}


@app.get("/api/alerts")
def get_alerts(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
    return {"alerts": hub.db.get_recent_alerts(limit=limit)}


@app.get("/api/predictions")
def get_predictions(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
    return {"predictions": hub.db.get_recent_predictions(limit=limit)}


@app.get("/api/ml/metrics")
def get_ml_metrics() -> Dict[str, Any]:
    return {
        "anomaly": _load_json_report("anomaly_metrics.json"),
        "risk": _load_json_report("risk_metrics.json"),
    }


@app.post("/api/simulator/start")
def start_simulator(req: SimulatorRequest) -> Dict[str, Any]:
    if TELEMETRY_MODE == "hardware":
        raise HTTPException(
            status_code=409,
            detail="Simulator controls are locked while SENTINEL_TELEMETRY_MODE=hardware.",
        )
    try:
        return hub.simulator.start(mode=req.mode, interval=req.interval)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/simulator/mode")
def change_simulator_mode(req: SimulatorRequest) -> Dict[str, Any]:
    if TELEMETRY_MODE == "hardware":
        raise HTTPException(
            status_code=409,
            detail="Simulator controls are locked while SENTINEL_TELEMETRY_MODE=hardware.",
        )
    try:
        return hub.simulator.set_mode(req.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/simulator/stop")
def stop_simulator() -> Dict[str, Any]:
    return hub.simulator.stop()


@app.post("/api/db/backup")
def create_db_backup() -> Dict[str, Any]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = hub.db.db_path.parent / "backups" / f"sentinel_backup_{stamp}.db"
    created = hub.db.backup(backup_path)
    return {
        "status": "ok",
        "backup_path": str(created),
        "size_bytes": created.stat().st_size,
    }


@app.get("/api/report/export")
def export_safety_report() -> JSONResponse:
    stats = hub.db.get_summary_stats()
    sim_count = stats.get("simulated_readings", 0)
    non_sim_count = stats.get("non_simulated_readings", 0)

    if non_sim_count > 0 and sim_count == 0:
        provenance_notice = (
            f"Telemetry stream records {non_sim_count} non-simulated/hardware reading(s) under "
            f"SENTINEL_TELEMETRY_MODE={TELEMETRY_MODE}; verify field calibration and provenance tags."
        )
    elif non_sim_count > 0 and sim_count > 0:
        provenance_notice = (
            f"Mixed telemetry history detected: {sim_count} simulated reading(s) and {non_sim_count} "
            f"non-simulated reading(s) processed by QNX OS 8.0 IPC."
        )
    else:
        provenance_notice = (
            f"All {sim_count} persisted reading(s) originated from the controlled vehicle sensor simulator "
            f"(SENTINEL_TELEMETRY_MODE={TELEMETRY_MODE}) and were evaluated natively by QNX OS 8.0 IPC."
        )

    report = {
        "report_title": "QNX Sentinel AI - Safety & Predictive Telemetry Report",
        "generated_at_utc": utc_now_iso(),
        "telemetry_mode": TELEMETRY_MODE,
        "provenance_summary": {
            "total_readings": stats.get("total_readings", 0),
            "simulated_readings": sim_count,
            "non_simulated_readings": non_sim_count,
            "sensor_fault_alerts": stats.get("sensor_fault_alerts", 0),
            "provenance_mismatch_alerts": stats.get("provenance_mismatch_alerts", 0),
        },
        "data_provenance_notice": provenance_notice,
        "ml_disclaimer": (
            "ML anomaly scores and H=5 lookahead risk estimates are calibrated on synthetic physics-coupled "
            "telemetry. Deterministic QNX OS 8.0 rule/fault checks retain primary safety authority, and ML "
            "inference is bypassed whenever SENSOR_FAULT or invalid sensor bounds occur."
        ),
        "summary_stats": stats,
        "qnx_health": hub.collector.last_qnx_health if hub.collector else None,
        "recent_alerts": hub.db.get_recent_alerts(limit=25),
        "recent_ml_predictions": hub.db.get_recent_predictions(limit=20),
    }
    return JSONResponse(
        content=report,
        headers={"Content-Disposition": "attachment; filename=qnx_sentinel_safety_report.json"},
    )


@app.get("/api/i18n/{lang}")
def get_i18n_bundle(lang: str) -> Dict[str, Any]:
    safe_lang = "".join(c for c in lang.lower() if c.isalnum() or c in ("-", "_")) or "en"
    bundle_path = I18N_DIR / f"{safe_lang}.json"
    if bundle_path.exists():
        return json.loads(bundle_path.read_text(encoding="utf-8"))
    en_path = I18N_DIR / "en.json"
    if en_path.exists():
        return json.loads(en_path.read_text(encoding="utf-8"))
    return {"lang": "en", "strings": {}}


@app.websocket("/ws/telemetry")
async def websocket_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    with hub._clients_lock:
        hub.clients.add(ws)
    try:
        with hub._state_lock:
            initial = hub.latest_envelope
        if initial is not None:
            await asyncio.wait_for(ws.send_text(json.dumps(initial)), timeout=1.5)
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        with hub._clients_lock:
            hub.clients.discard(ws)
