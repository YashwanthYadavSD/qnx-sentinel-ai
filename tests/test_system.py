from __future__ import annotations

import json
import math
import re
import socket
import sqlite3
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app import LiveHub
from backend.qnx_collector import QnxTelemetryCollector
from database.db import SentinelDatabase
from ml_engine.features import compute_feature_dict
from ml_engine.predictor import SentinelMLEngine
from sensor_simulator.scenarios import SCENARIO_MODES, VehicleSensorSimulator

EXPECTED_LANGS = ("en", "hi", "kn", "te", "ta", "ml", "mr", "bn")


def test_simulator_modes_and_provenance() -> None:
    for mode in SCENARIO_MODES:
        sim = VehicleSensorSimulator(mode=mode, seed=7)
        samples = [sim.next_sample() for _ in range(6)]
        assert len(samples) == 6
        assert all(s["is_simulated"] is True for s in samples)
        assert all(str(s["source_tag"]).startswith("sim_") for s in samples)

    overheat = VehicleSensorSimulator(mode="overheat", seed=1)
    temps = [overheat.next_sample()["engine_temp_c"] for _ in range(8)]
    assert max(temps) >= 105.0

    crit = VehicleSensorSimulator(mode="combined_critical", seed=1)
    last = [crit.next_sample() for _ in range(6)][-1]
    assert last["engine_temp_c"] >= 110.0
    assert last["battery_voltage_v"] <= 11.6
    assert last["brake_temp_c"] >= 400.0

    sim_fault = VehicleSensorSimulator(mode="normal", seed=3)
    assert sim_fault.next_fault_sample("nan_engine_temp")["engine_temp_c"] == "NaN"
    assert "oil_pressure_kpa" not in sim_fault.next_fault_sample("missing_oil_pressure")


def test_sqlite_persistence_and_alert_creation(tmp_path: Path) -> None:
    db = SentinelDatabase(tmp_path / "test_sentinel.db")
    try:
        r1 = db.insert_telemetry({
            "sequence_id": 1, "timestamp_ms": 1700000001000, "is_simulated": True,
            "source_tag": "sim_normal", "hostname": "qnx-sentinel", "qnx_release": "8.0.0",
            "engine_temp_c": 88.0, "battery_voltage_v": 13.8, "vehicle_speed_kmh": 62.0,
            "oil_pressure_kpa": 310.0, "rpm": 2300.0, "brake_temp_c": 140.0,
            "rule_safety_level": "NORMAL", "rule_reason_mask": 0,
            "rule_summary": "all_sensors_within_nominal_limits",
            "ipc_messages_processed": 1, "heartbeat_pulses": 1, "ipc_latency_us": 3,
            "uptime_sec": 1, "data_free_mb": 58.1,
        })
        r2 = db.insert_telemetry({
            "sequence_id": 2, "timestamp_ms": 1700000002000, "is_simulated": True,
            "source_tag": "sim_overheat", "hostname": "qnx-sentinel", "qnx_release": "8.0.0",
            "engine_temp_c": 115.0, "battery_voltage_v": 11.1, "vehicle_speed_kmh": 142.0,
            "oil_pressure_kpa": 115.0, "rpm": 5600.0, "brake_temp_c": 445.0,
            "rule_safety_level": "CRITICAL", "rule_reason_mask": 117,
            "rule_summary": "engine_temp_critical",
            "ipc_messages_processed": 2, "heartbeat_pulses": 2, "ipc_latency_us": 5,
            "uptime_sec": 2, "data_free_mb": 58.1,
        })
        db.insert_ml_prediction(
            reading_id=r2, timestamp_ms=1700000002000, anomaly_flag=True,
            anomaly_score=0.81, anomaly_explanation="Test anomaly",
            risk_level="Critical", risk_probability=0.99,
            risk_explanation="Test risk", top_contributing_features=[{"feature": "engine_temp_c", "z_score": 5.0}],
            model_version="test-v1",
        )
        stats = db.get_summary_stats()
        assert r1 == 1 and r2 == 2
        assert stats["total_readings"] == 2
        assert stats["total_alerts"] == 1
        assert stats["critical_alerts"] == 1
        assert stats["total_ml_predictions"] == 1
    finally:
        db.close()


def test_db_migrations_faults_and_backup(tmp_path: Path) -> None:
    legacy_db = tmp_path / "legacy_sentinel.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript("""
        CREATE TABLE sensor_readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at_utc TEXT NOT NULL,
            sequence_id INTEGER NOT NULL, timestamp_ms INTEGER NOT NULL,
            is_simulated INTEGER NOT NULL, source_tag TEXT NOT NULL,
            qnx_hostname TEXT NOT NULL, qnx_release TEXT NOT NULL,
            engine_temp_c REAL NOT NULL, battery_voltage_v REAL NOT NULL,
            vehicle_speed_kmh REAL NOT NULL, oil_pressure_kpa REAL NOT NULL,
            rpm REAL NOT NULL, brake_temp_c REAL NOT NULL,
            rule_safety_level TEXT NOT NULL, rule_reason_mask INTEGER NOT NULL,
            rule_summary TEXT NOT NULL, ipc_messages_processed INTEGER NOT NULL,
            heartbeat_pulses INTEGER NOT NULL, ipc_latency_us INTEGER NOT NULL,
            uptime_sec INTEGER NOT NULL, data_free_mb REAL NOT NULL
        );
        CREATE TABLE ml_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, reading_id INTEGER,
            created_at_utc TEXT NOT NULL, timestamp_ms INTEGER NOT NULL,
            anomaly_flag INTEGER NOT NULL, anomaly_score REAL NOT NULL,
            anomaly_explanation TEXT NOT NULL, risk_level TEXT NOT NULL,
            risk_probability REAL NOT NULL, risk_explanation TEXT NOT NULL,
            top_contributing_features TEXT NOT NULL, model_version TEXT NOT NULL
        );
    """)
    conn.close()

    db = SentinelDatabase(legacy_db)
    try:
        ok, detail = db.integrity_check()
        assert ok and detail.lower() == "ok"

        db.insert_telemetry({
            "sequence_id": 10, "timestamp_ms": 1700000010000, "is_simulated": True,
            "source_tag": "sim_fault", "engine_temp_c": 250.0, "battery_voltage_v": 13.8,
            "vehicle_speed_kmh": 60.0, "oil_pressure_kpa": 310.0, "rpm": 2200.0,
            "brake_temp_c": 140.0, "rule_safety_level": "SENSOR_FAULT", "rule_fault_mask": 1,
            "rule_summary": "sensor_fault_out_of_range", "provenance_mode": "provenance_mismatch",
            "provenance_reason": "test_spoof", "safety_eval_us": 2, "ipc_roundtrip_us": 95,
        })
        stats = db.get_summary_stats()
        assert stats["sensor_fault_alerts"] == 1
        assert stats["provenance_mismatch_alerts"] == 1
        backup_file = db.backup(tmp_path / "backups" / "copy.db")
        assert backup_file.exists() and backup_file.stat().st_size > 0
    finally:
        db.close()


def test_ml_models_metrics_and_inference() -> None:
    anom_metrics = json.loads((ROOT_DIR / "ml_engine" / "reports" / "anomaly_metrics.json").read_text(encoding="utf-8"))
    risk_metrics = json.loads((ROOT_DIR / "ml_engine" / "reports" / "risk_metrics.json").read_text(encoding="utf-8"))
    assert anom_metrics["roc_auc"] >= 0.90
    assert anom_metrics["f1_score"] >= 0.80
    assert risk_metrics["accuracy"] >= 0.90
    assert risk_metrics["macro_f1"] >= 0.90
    assert risk_metrics["calibration"]["top_class_ece"] <= 0.10
    assert risk_metrics["pre_critical_escalation"]["elevated_roc_auc"] >= 0.95

    engine = SentinelMLEngine()
    normal_res = engine.analyze({
        "engine_temp_c": 88.0, "battery_voltage_v": 13.85, "vehicle_speed_kmh": 65.0,
        "oil_pressure_kpa": 315.0, "rpm": 2400.0, "brake_temp_c": 145.0,
    })
    assert normal_res["anomaly_flag"] is False
    assert normal_res["risk_level"] == "Low"
    assert normal_res["anomaly_score"] <= 0.50

    crit_res = engine.analyze({
        "engine_temp_c": 116.0, "battery_voltage_v": 11.1, "vehicle_speed_kmh": 142.0,
        "oil_pressure_kpa": 118.0, "rpm": 5600.0, "brake_temp_c": 445.0,
    })
    assert crit_res["anomaly_flag"] is True
    assert crit_res["anomaly_score"] >= 0.50
    assert crit_res["risk_level"] in ("High", "Critical")
    assert len(crit_res["top_contributing_features"]) >= 3


def test_ml_fault_and_calibration_guards() -> None:
    r1 = {
        "engine_temp_c": 88.0, "battery_voltage_v": 13.8, "vehicle_speed_kmh": 60.0,
        "oil_pressure_kpa": 310.0, "rpm": 2200.0, "brake_temp_c": 140.0,
        "sequence_id": 1, "timestamp_ms": 1000,
    }
    r2 = {
        "engine_temp_c": 104.0, "battery_voltage_v": 13.7, "vehicle_speed_kmh": 65.0,
        "oil_pressure_kpa": 300.0, "rpm": 2300.0, "brake_temp_c": 150.0,
        "sequence_id": 2, "timestamp_ms": 12000,
    }
    feats = compute_feature_dict(r2, r1)
    assert feats["delta_engine_temp_c"] == 0.0 and feats["delta_brake_temp_c"] == 0.0

    eng = SentinelMLEngine()
    stopped = eng.analyze({
        "engine_temp_c": 68.0, "battery_voltage_v": 12.6, "vehicle_speed_kmh": 0.0,
        "oil_pressure_kpa": 0.0, "rpm": 0.0, "brake_temp_c": 42.0,
    })
    assert stopped["ml_skipped"] is False
    assert stopped["risk_level"] == "Low"

    eng.analyze(r1)
    prev_before = dict(eng.anomaly_detector._previous_reading)
    fault_out = eng.analyze({
        "rule_safety_level": "SENSOR_FAULT", "rule_fault_mask": 1,
        "engine_temp_c": 0.0, "battery_voltage_v": 0.0, "vehicle_speed_kmh": 0.0,
        "oil_pressure_kpa": 0.0, "rpm": 0.0, "brake_temp_c": 0.0,
    })
    nan_out = eng.analyze({
        "engine_temp_c": math.nan, "battery_voltage_v": 13.8, "vehicle_speed_kmh": 60.0,
        "oil_pressure_kpa": 310.0, "rpm": 2200.0, "brake_temp_c": 140.0,
    })
    assert fault_out["ml_skipped"] is True and fault_out["risk_level"] == "Unknown"
    assert nan_out["ml_skipped"] is True and nan_out["risk_level"] == "Unknown"
    assert eng.anomaly_detector._previous_reading == prev_before


def test_collector_isolation_and_hub_fault_bypass(tmp_path: Path) -> None:
    col_db = SentinelDatabase(tmp_path / "col_iso.db")
    try:
        def _boom(_pkt: dict, _rid: int) -> None:
            raise RuntimeError("injected_callback_failure")

        col = QnxTelemetryCollector(db=col_db, on_reading=_boom)
        pkt = {
            "sequence_id": 1, "timestamp_ms": 1700000020000, "is_simulated": True,
            "source_tag": "sim_normal", "engine_temp_c": 88.0, "battery_voltage_v": 13.8,
            "vehicle_speed_kmh": 60.0, "oil_pressure_kpa": 310.0, "rpm": 2200.0,
            "brake_temp_c": 140.0, "rule_safety_level": "NORMAL", "rule_reason_mask": 0,
            "rule_fault_mask": 0, "rule_summary": "all_sensors_within_nominal_limits",
        }
        assert col._handle_line(json.dumps(pkt)) is True
        assert col.messages_persisted == 1
        assert col.callback_errors == 1
        assert col._handle_line("{invalid_json") is False
        assert col.malformed_lines == 1
    finally:
        col_db.close()

    hub = LiveHub(db_path=tmp_path / "hub_iso.db")
    try:
        fault_pkt = {
            "sequence_id": 2, "timestamp_ms": 1700000021000, "is_simulated": True,
            "source_tag": "sim_fault", "engine_temp_c": 250.0, "battery_voltage_v": 13.8,
            "vehicle_speed_kmh": 60.0, "oil_pressure_kpa": 310.0, "rpm": 2200.0,
            "brake_temp_c": 140.0, "rule_safety_level": "SENSOR_FAULT", "rule_fault_mask": 1,
            "rule_summary": "sensor_fault_out_of_range", "provenance_mode": "simulated",
        }
        rid = hub.db.insert_telemetry(fault_pkt)
        hub.on_qnx_reading(fault_pkt, rid)
        assert hub.db.get_summary_stats()["total_ml_predictions"] == 0
        assert hub.latest_envelope is not None
        assert hub.latest_envelope["ml"]["ml_skipped"] is True
        assert hub.latest_envelope["ml"]["risk_level"] == "Unknown"
    finally:
        hub.db.close()


def test_i18n_eight_languages_parity() -> None:
    en_bundle = json.loads((ROOT_DIR / "i18n" / "en.json").read_text(encoding="utf-8"))
    for code in EXPECTED_LANGS:
        path = ROOT_DIR / "i18n" / f"{code}.json"
        assert path.exists(), f"Missing locale file: {path}"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        assert bundle["lang"] == code
        for sec in ("strings", "modes", "levels", "rules", "features", "templates"):
            assert set(bundle[sec].keys()) == set(en_bundle[sec].keys())
            assert all(str(v).strip() != "" for v in bundle[sec].values())


def test_dashboard_security_and_dom_parity() -> None:
    html = (ROOT_DIR / "dashboard" / "index.html").read_text(encoding="utf-8")
    js = (ROOT_DIR / "dashboard" / "app.js").read_text(encoding="utf-8")
    css = (ROOT_DIR / "dashboard" / "styles.css").read_text(encoding="utf-8")

    assert "innerHTML" not in js
    assert "IsolationForest + GradientBoosting" not in html
    assert "devicePixelRatio" in js
    assert ".level-fault" in css and ".level-unknown" in css

    html_ids = set(re.findall(r'id="([^"]+)"', html))
    js_ids = set(re.findall(r'\$\("([^"]+)"\)', js))
    assert not (js_ids - html_ids)


def test_fastapi_endpoints() -> None:
    from backend.app import app
    client = TestClient(app)

    assert client.get("/").status_code == 200
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["db_integrity"]["ok"] is True

    assert client.get("/api/overview").status_code == 200
    assert client.get("/api/ml/metrics").status_code == 200

    rep = client.get("/api/report/export")
    assert rep.status_code == 200
    rep_json = rep.json()
    assert "provenance_summary" in rep_json and "ml_disclaimer" in rep_json

    assert client.post("/api/simulator/mode", json={"mode": "invalid_xyz"}).status_code == 400

    for code in EXPECTED_LANGS:
        r = client.get(f"/api/i18n/{code}")
        assert r.status_code == 200
        assert r.json()["lang"] == code


def test_hardware_mode_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    import backend.app as backend_app
    monkeypatch.setattr(backend_app, "TELEMETRY_MODE", "hardware")
    client = TestClient(backend_app.app)
    assert client.post("/api/simulator/start", json={"mode": "normal", "interval": 1.0}).status_code == 409
    assert client.post("/api/simulator/mode", json={"mode": "normal"}).status_code == 409


def test_live_qnx_vm_roundtrip_if_reachable() -> None:
    try:
        telem = socket.create_connection(("192.168.56.102", 9100), timeout=2.0)
        ingest = socket.create_connection(("192.168.56.102", 9101), timeout=2.0)
    except OSError:
        pytest.skip("Live QNX VM daemon not reachable on 192.168.56.102:9100/9101")
        return

    try:
        telem.settimeout(3.0)
        probes = [
            {
                "sequence_id": 9997, "timestamp_ms": int(time.time() * 1000),
                "is_simulated": True, "source_tag": "pytest_qnx_stopped",
                "engine_temp_c": 70.0, "battery_voltage_v": 12.6, "vehicle_speed_kmh": 0.0,
                "oil_pressure_kpa": 0.0, "rpm": 0.0, "brake_temp_c": 42.0,
            },
            {
                "sequence_id": 9998, "timestamp_ms": int(time.time() * 1000) + 1,
                "is_simulated": True, "source_tag": "pytest_qnx_fault",
                "engine_temp_c": 250.0, "battery_voltage_v": 13.8, "vehicle_speed_kmh": 60.0,
                "oil_pressure_kpa": 310.0, "rpm": 2200.0, "brake_temp_c": 140.0,
            },
            {
                "sequence_id": 9999, "timestamp_ms": int(time.time() * 1000) + 2,
                "is_simulated": True, "source_tag": "pytest_qnx_roundtrip",
                "engine_temp_c": 115.2, "battery_voltage_v": 11.2, "vehicle_speed_kmh": 140.0,
                "oil_pressure_kpa": 120.0, "rpm": 5500.0, "brake_temp_c": 440.0,
            },
        ]
        for p in probes:
            ingest.sendall((json.dumps(p) + "\n").encode("utf-8"))

        found_map: dict[str, dict] = {}
        resp_buf = ""
        deadline = time.time() + 4.0
        while time.time() < deadline and len(found_map) < len(probes):
            chunk = telem.recv(8192).decode("utf-8", errors="replace")
            if not chunk:
                break
            resp_buf += chunk
            while "\n" in resp_buf:
                line, resp_buf = resp_buf.split("\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    pkt = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tag = pkt.get("source_tag")
                if tag in {"pytest_qnx_stopped", "pytest_qnx_fault", "pytest_qnx_roundtrip"}:
                    found_map[tag] = pkt

        assert set(found_map.keys()) == {"pytest_qnx_stopped", "pytest_qnx_fault", "pytest_qnx_roundtrip"}
        assert found_map["pytest_qnx_stopped"]["rule_safety_level"] == "NORMAL"
        assert found_map["pytest_qnx_fault"]["rule_safety_level"] == "SENSOR_FAULT"
        assert int(found_map["pytest_qnx_fault"].get("rule_fault_mask", 0)) != 0

        crit_pkt = found_map["pytest_qnx_roundtrip"]
        assert crit_pkt["source"] == "qnx_native_core"
        assert crit_pkt["qnx_os"] == "QNX"
        assert crit_pkt["rule_safety_level"] == "CRITICAL"
        assert crit_pkt["provenance_mode"] == "simulated"
        assert "safety_eval_us" in crit_pkt and "ipc_roundtrip_us" in crit_pkt
    finally:
        ingest.close()
        telem.close()
