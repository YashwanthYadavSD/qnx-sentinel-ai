from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import TextIO

try:
    from sensor_simulator.scenarios import FAULT_KINDS, SCENARIO_MODES, VehicleSensorSimulator
except ModuleNotFoundError:
    from scenarios import FAULT_KINDS, SCENARIO_MODES, VehicleSensorSimulator

CSV_FIELDS = [
    "sequence_id",
    "timestamp_ms",
    "is_simulated",
    "source_tag",
    "engine_temp_c",
    "battery_voltage_v",
    "vehicle_speed_kmh",
    "oil_pressure_kpa",
    "rpm",
    "brake_temp_c",
]

DEFAULT_HOST = os.getenv("SENTINEL_QNX_HOST", "192.168.56.102")
DEFAULT_PORT = int(os.getenv("SENTINEL_QNX_INGEST_PORT", "9101"))


class TcpJsonlClient:
    """Persistent newline-delimited JSON TCP sender with automatic reconnect."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 3.0) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: socket.socket | None = None

    def _connect(self) -> None:
        self.close()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.connect((self.host, self.port))
        self._sock = sock

    def send_record(self, record: dict) -> bool:
        payload = (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        for _ in range(2):
            try:
                if self._sock is None:
                    self._connect()
                assert self._sock is not None
                self._sock.sendall(payload)
                return True
            except OSError:
                self.close()
        return False

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QNX Sentinel AI - Vehicle Sensor Simulator")
    parser.add_argument("--host", default=DEFAULT_HOST, help="QNX VM ingest host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="QNX VM ingest TCP port")
    parser.add_argument("--mode", default="normal", choices=SCENARIO_MODES, help="Simulation profile")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between sensor samples")
    parser.add_argument("--count", type=int, default=0, help="Number of samples (0 = continuous)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--fault-every", type=int, default=0, help="Inject a fault frame every N samples (0 = disabled)")
    parser.add_argument("--fault-kind", default="out_of_range_temp", choices=FAULT_KINDS, help="Fault frame kind when --fault-every > 0")
    parser.add_argument("--offline", action="store_true", help="Do not open TCP connection to QNX VM")
    parser.add_argument("--out-jsonl", type=Path, default=None, help="Optional JSONL output file")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional CSV output file")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-sample stdout logs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.interval <= 0:
        raise SystemExit("--interval must be greater than 0.")
    sim = VehicleSensorSimulator(mode=args.mode, seed=args.seed)
    tcp_client = None if args.offline else TcpJsonlClient(args.host, args.port)

    jsonl_fp: TextIO | None = None
    csv_fp: TextIO | None = None
    csv_writer: csv.DictWriter | None = None

    if args.out_jsonl:
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        jsonl_fp = args.out_jsonl.open("w", encoding="utf-8", newline="\n")

    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        csv_fp = args.out_csv.open("w", encoding="utf-8", newline="")
        csv_writer = csv.DictWriter(csv_fp, fieldnames=CSV_FIELDS, extrasaction="ignore")
        csv_writer.writeheader()

    target_desc = "OFFLINE" if args.offline else f"{args.host}:{args.port}"
    print(f"[Simulator] Starting mode='{args.mode}' interval={args.interval}s target={target_desc}")

    sent_count = 0
    try:
        while args.count <= 0 or sent_count < args.count:
            sent_count += 1
            if args.fault_every > 0 and sent_count % args.fault_every == 0:
                sample = sim.next_fault_sample(args.fault_kind)
            else:
                sample = sim.next_sample()

            delivered = True
            if tcp_client is not None:
                delivered = tcp_client.send_record(sample)

            if jsonl_fp is not None:
                jsonl_fp.write(json.dumps(sample) + "\n")
                jsonl_fp.flush()

            if csv_writer is not None and csv_fp is not None:
                csv_writer.writerow(sample)
                csv_fp.flush()

            if not args.quiet:
                status = "OFFLINE" if args.offline else ("SENT" if delivered else "RETRY")
                print(
                    f"[{status}] #{sample.get('sequence_id', 0):03d} ({sample.get('source_tag')}) "
                    f"Temp={sample.get('engine_temp_c', 'MISSING')}C Batt={sample.get('battery_voltage_v', 'MISSING')}V "
                    f"Speed={sample.get('vehicle_speed_kmh', 'MISSING')}km/h Oil={sample.get('oil_pressure_kpa', 'MISSING')}kPa "
                    f"RPM={sample.get('rpm', 'MISSING')} Brake={sample.get('brake_temp_c', 'MISSING')}C"
                )

            if args.count > 0 and sent_count >= args.count:
                break
            time.sleep(max(0.05, args.interval))
    except KeyboardInterrupt:
        print("\n[Simulator] Stopped by user.")
    finally:
        if tcp_client is not None:
            tcp_client.close()
        if jsonl_fp is not None:
            jsonl_fp.close()
        if csv_fp is not None:
            csv_fp.close()

    print(f"[Simulator] Completed {sent_count} simulated samples.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
