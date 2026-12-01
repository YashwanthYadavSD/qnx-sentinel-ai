from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database.db import SentinelDatabase

TelemetryCallback = Callable[[Dict[str, Any], int], None]

DEFAULT_QNX_HOST = os.getenv("SENTINEL_QNX_HOST", "192.168.56.102")
DEFAULT_QNX_PORT = int(os.getenv("SENTINEL_QNX_TELEMETRY_PORT", os.getenv("SENTINEL_QNX_PORT", "9100")))
MAX_LINE_BYTES = 32768
MAX_BUFFER_BYTES = 65536


class QnxTelemetryCollector:
    """Subscribes to QNX native telemetry TCP stream (:9100) and stores readings in SQLite."""

    def __init__(
        self,
        db: SentinelDatabase,
        host: str = DEFAULT_QNX_HOST,
        port: int = DEFAULT_QNX_PORT,
        on_reading: Optional[TelemetryCallback] = None,
    ) -> None:
        self.db = db
        self.host = host
        self.port = port
        self.on_reading = on_reading
        self.connected = False
        self.messages_persisted = 0
        self.packets_received = 0
        self.malformed_lines = 0
        self.callback_errors = 0
        self.last_error: Optional[str] = None
        self.last_callback_error: Optional[str] = None
        self.last_qnx_health: Optional[Dict[str, Any]] = None
        self._last_seen_key: Optional[tuple[int, int]] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start_background(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self.run, kwargs={"max_messages": 0}, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _handle_line(self, line: str) -> bool:
        line = line.strip()
        if not line:
            return False
        if len(line) > MAX_LINE_BYTES:
            self.malformed_lines += 1
            return False
        try:
            packet = json.loads(line)
        except json.JSONDecodeError:
            self.malformed_lines += 1
            return False

        if not isinstance(packet, dict):
            self.malformed_lines += 1
            return False

        self.packets_received += 1
        self.last_qnx_health = {
            "qnx_os": packet.get("qnx_os"),
            "qnx_release": packet.get("qnx_release"),
            "qnx_arch": packet.get("qnx_arch"),
            "hostname": packet.get("hostname"),
            "ipc_messages_processed": packet.get("ipc_messages_processed"),
            "heartbeat_pulses": packet.get("heartbeat_pulses"),
            "ipc_latency_us": packet.get("ipc_latency_us"),
            "safety_eval_us": packet.get("safety_eval_us"),
            "ipc_roundtrip_us": packet.get("ipc_roundtrip_us"),
            "sensor_fault_count": packet.get("sensor_fault_count"),
            "provenance_mismatch_count": packet.get("provenance_mismatch_count"),
            "provenance_mode": packet.get("provenance_mode"),
            "provenance_reason": packet.get("provenance_reason"),
            "rule_safety_level": packet.get("rule_safety_level"),
            "rule_fault_mask": packet.get("rule_fault_mask"),
            "is_simulated": packet.get("is_simulated"),
            "source_tag": packet.get("source_tag"),
            "uptime_sec": packet.get("uptime_sec"),
            "data_free_mb": packet.get("data_free_mb"),
        }

        try:
            seq_id = int(packet.get("sequence_id", 0))
            ts_ms = int(packet.get("timestamp_ms", 0))
        except (TypeError, ValueError):
            self.malformed_lines += 1
            return False

        if seq_id <= 0 or ts_ms <= 0:
            return False

        dedup_key = (seq_id, ts_ms)
        if dedup_key == self._last_seen_key:
            return False
        self._last_seen_key = dedup_key

        # Stage 1: Deterministic QNX telemetry persistence must succeed independently of ML/WebSocket
        reading_id = self.db.insert_telemetry(packet)
        self.messages_persisted += 1

        # Stage 2: Isolate downstream callback (ML inference + WebSocket broadcast)
        if self.on_reading is not None:
            try:
                self.on_reading(packet, reading_id)
            except Exception as exc:
                self.callback_errors += 1
                self.last_callback_error = str(exc)
                try:
                    self.db.log_system_event("qnx_collector", "callback_error", str(exc))
                except Exception:
                    pass
        return True

    def run(self, max_messages: int = 0) -> int:
        while not self._stop_event.is_set():
            buffer = ""
            sock: Optional[socket.socket] = None
            try:
                sock = socket.create_connection((self.host, self.port), timeout=4.0)
                sock.settimeout(1.0)
                self.connected = True
                self.last_error = None
                self.db.log_system_event("qnx_collector", "connected", f"Connected to {self.host}:{self.port}")

                while not self._stop_event.is_set():
                    try:
                        chunk = sock.recv(4096)
                    except socket.timeout:
                        continue
                    if not chunk:
                        raise ConnectionError("QNX telemetry stream closed by remote host")

                    buffer += chunk.decode("utf-8", errors="replace")
                    if len(buffer) > MAX_BUFFER_BYTES and "\n" not in buffer:
                        self.malformed_lines += 1
                        buffer = ""
                        continue

                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        persisted = self._handle_line(line)
                        if persisted and max_messages > 0 and self.messages_persisted >= max_messages:
                            return self.messages_persisted
            except OSError as exc:
                self.connected = False
                self.last_error = str(exc)
                time.sleep(1.0)
            finally:
                self.connected = False
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
        return self.messages_persisted


def main() -> int:
    parser = argparse.ArgumentParser(description="QNX Sentinel AI - Live QNX Telemetry Collector")
    parser.add_argument("--host", default=DEFAULT_QNX_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_QNX_PORT)
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--max-messages", type=int, default=0, help="Stop after N persisted readings (0 = forever)")
    args = parser.parse_args()

    db = SentinelDatabase(args.db_path) if args.db_path else SentinelDatabase()
    collector = QnxTelemetryCollector(db=db, host=args.host, port=args.port)

    def _print_cb(packet: Dict[str, Any], reading_id: int) -> None:
        print(
            f"[DB #{reading_id:03d}] seq={packet['sequence_id']} "
            f"level={packet['rule_safety_level']} temp={packet['engine_temp_c']}C "
            f"batt={packet['battery_voltage_v']}V lat={packet['ipc_latency_us']}us "
            f"summary={packet['rule_summary']}",
            flush=True,
        )

    collector.on_reading = _print_cb
    print(f"[Collector] Subscribing to QNX telemetry at {args.host}:{args.port} -> {db.db_path}", flush=True)
    try:
        collector.run(max_messages=args.max_messages)
    except KeyboardInterrupt:
        print("\n[Collector] Stopped by user.", flush=True)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
