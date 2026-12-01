from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Dict, List
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.features import ENGINE_RUNNING_RPM_FLOOR, add_episode_features
from sensor_simulator.scenarios import VehicleSensorSimulator

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "data" / "vehicle_telemetry_dataset.csv"
HORIZON_STEPS = 5
RISK_RANK = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}
RANK_TO_RISK = {v: k for k, v in RISK_RANK.items()}


def derive_ground_truth_labels(row: Dict) -> tuple[int, str]:
    """Assigns instantaneous physical ground-truth labels strictly from sensor telemetry (zero source_tag leakage)."""
    eng = float(row["engine_temp_c"])
    batt = float(row["battery_voltage_v"])
    spd = float(row["vehicle_speed_kmh"])
    oil = float(row["oil_pressure_kpa"])
    brk = float(row["brake_temp_c"])
    rpm = float(row["rpm"])
    engine_running = rpm >= ENGINE_RUNNING_RPM_FLOOR

    critical = (
        eng >= 110.0
        or batt <= 11.4
        or spd >= 135.0
        or (engine_running and oil <= 130.0)
        or rpm >= 5200.0
        or brk >= 420.0
    )
    if critical:
        return 1, "Critical"

    high = (
        eng >= 103.0
        or batt <= 11.8
        or spd >= 120.0
        or (engine_running and oil <= 165.0)
        or rpm >= 4450.0
        or brk >= 355.0
    )
    if high:
        return 1, "High"

    medium = (
        eng >= 98.0
        or batt < 12.1
        or batt >= 15.2
        or spd >= 110.0
        or (engine_running and oil < 180.0)
        or rpm >= 4000.0
        or brk >= 320.0
    )
    if medium:
        return 1, "Medium"

    return 0, "Low"


def _stamp_episode(rows: List[Dict], base_ts_ms: int, split: str, episode_id: str) -> List[Dict]:
    for idx, row in enumerate(rows):
        row["sequence_id"] = idx + 1
        row["timestamp_ms"] = base_ts_ms + idx * 1000
        a, r = derive_ground_truth_labels(row)
        row["is_anomaly"] = a
        row["current_risk_label"] = r

    usable = max(1, len(rows) - HORIZON_STEPS)
    stamped: List[Dict] = []
    for i in range(usable):
        lookahead = rows[i + 1 : i + 1 + HORIZON_STEPS]
        peak_rank = max(RISK_RANK[x["current_risk_label"]] for x in lookahead) if lookahead else RISK_RANK[rows[i]["current_risk_label"]]
        future_label = RANK_TO_RISK[peak_rank]
        out_row = dict(rows[i])
        out_row["split"] = split
        out_row["episode_id"] = episode_id
        out_row["risk_label"] = future_label
        out_row["future_risk_label"] = future_label
        out_row["future_is_elevated"] = int(peak_rank > 0)
        stamped.append(out_row)
    return stamped


def _make_progressive_episode(
    seed: int,
    mode: str,
    peak_scale: float,
    split: str,
    episode_id: str,
    base_ts_ms: int,
) -> List[Dict]:
    rng = random.Random(seed)
    rows: List[Dict] = []
    pre_steps = rng.randint(6, 8)
    ramp_steps = rng.randint(14, 18)
    hold_steps = rng.randint(10, 13)
    total = pre_steps + ramp_steps + hold_steps + HORIZON_STEPS

    for t in range(total):
        if t < pre_steps:
            prog = 0.0
        elif t < pre_steps + ramp_steps:
            prog = (t - pre_steps + 1) / float(ramp_steps)
        else:
            prog = 1.0
        sev = prog * peak_scale

        wave = math.sin(t * 0.35)
        spd = 62.0 + 10.0 * wave + rng.gauss(0.0, 0.8)
        rpm = 2000.0 + (spd - 60.0) * 14.0 + rng.gauss(0.0, 30.0)
        eng = 87.5 + 1.0 * wave + rng.gauss(0.0, 0.20)
        batt = 13.85 + rng.gauss(0.0, 0.025)
        oil = 310.0 + (rpm - 2000.0) * 0.025 + rng.gauss(0.0, 2.5)
        brk = 145.0 + max(0.0, -wave) * 24.0 + rng.gauss(0.0, 1.8)

        if mode == "overheat":
            eng = 89.0 + 26.0 * sev + rng.gauss(0.0, 0.20)
            oil = 305.0 - 80.0 * sev + rng.gauss(0.0, 2.5)
        elif mode == "battery_drain":
            batt = 13.65 - 2.65 * sev + rng.gauss(0.0, 0.025)
        elif mode == "overspeed":
            spd = 72.0 + 72.0 * sev + rng.gauss(0.0, 0.9)
            rpm = 2350.0 + 3250.0 * sev + rng.gauss(0.0, 35.0)
            eng = 90.0 + 16.0 * sev + rng.gauss(0.0, 0.20)
            brk = 165.0 + 185.0 * sev + rng.gauss(0.0, 2.0)
        elif mode == "low_oil_pressure":
            oil = 295.0 - 185.0 * sev + rng.gauss(0.0, 2.5)
            eng = 89.5 + 15.5 * sev + rng.gauss(0.0, 0.20)
        elif mode == "brake_fade":
            spd = 86.0 - 12.0 * sev + rng.gauss(0.0, 0.9)
            brk = 175.0 + 275.0 * sev + rng.gauss(0.0, 2.0)
        elif mode == "combined_critical":
            spd = 76.0 + 68.0 * sev + rng.gauss(0.0, 0.9)
            rpm = 2500.0 + 3100.0 * sev + rng.gauss(0.0, 35.0)
            eng = 90.5 + 24.5 * sev + rng.gauss(0.0, 0.20)
            batt = 13.5 - 2.4 * sev + rng.gauss(0.0, 0.025)
            oil = 290.0 - 180.0 * sev + rng.gauss(0.0, 2.5)
            brk = 180.0 + 270.0 * sev + rng.gauss(0.0, 2.0)

        rows.append({
            "is_simulated": True,
            "source_tag": f"sim_{mode}",
            "engine_temp_c": round(max(20.0, eng), 2),
            "battery_voltage_v": round(max(9.2, min(16.0, batt)), 2),
            "vehicle_speed_kmh": round(max(0.0, spd), 2),
            "oil_pressure_kpa": round(max(40.0, oil), 2),
            "rpm": round(max(750.0, rpm), 1),
            "brake_temp_c": round(max(25.0, brk), 2),
        })

    return _stamp_episode(rows, base_ts_ms, split, episode_id)


def _make_stopped_episode(seed: int, split: str, episode_id: str, base_ts_ms: int, count: int = 16) -> List[Dict]:
    rng = random.Random(seed)
    rows: List[Dict] = []
    for _ in range(count + HORIZON_STEPS):
        rows.append({
            "is_simulated": True,
            "source_tag": "sim_parked",
            "engine_temp_c": round(68.0 + rng.gauss(0.0, 1.0), 2),
            "battery_voltage_v": round(12.65 + rng.gauss(0.0, 0.03), 2),
            "vehicle_speed_kmh": 0.0,
            "oil_pressure_kpa": 0.0,
            "rpm": 0.0,
            "brake_temp_c": round(42.0 + rng.gauss(0.0, 0.8), 2),
        })
    return _stamp_episode(rows, base_ts_ms, split, episode_id)


def build_dataset(out_path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    rows: List[Dict] = []
    fault_modes = ["overheat", "battery_drain", "overspeed", "low_oil_pressure", "brake_fade", "combined_critical"]
    ts_cursor = 1_700_000_000_000

    # Train: normal driving baseline (disjoint seeds 100..123)
    for i in range(24):
        sim = VehicleSensorSimulator(mode="normal", seed=100 + i)
        ep_rows = [sim.next_sample() for _ in range(55 + HORIZON_STEPS)]
        rows.extend(_stamp_episode(ep_rows, ts_cursor, "train", f"ep_train_norm_{i:02d}"))
        ts_cursor += 120_000

    # Train: parked / engine-stopped nominal episodes
    for i in range(5):
        rows.extend(_make_stopped_episode(220 + i, "train", f"ep_train_parked_{i:02d}", ts_cursor))
        ts_cursor += 60_000

    # Train: 9 progressive episodes per mode (3 Medium, 3 High, 3 Critical) so all CV folds cover every mode+tier
    mode_scales = {
        "overheat": [0.43, 0.47, 0.51, 0.65, 0.71, 0.76, 0.94, 1.00, 1.05],
        "battery_drain": [0.63, 0.65, 0.67, 0.75, 0.78, 0.81, 0.94, 1.00, 1.05],
        "overspeed": [0.56, 0.59, 0.62, 0.71, 0.75, 0.78, 0.94, 1.00, 1.05],
        "low_oil_pressure": [0.65, 0.67, 0.685, 0.75, 0.79, 0.83, 0.94, 1.00, 1.05],
        "brake_fade": [0.57, 0.60, 0.62, 0.71, 0.75, 0.79, 0.94, 1.00, 1.05],
        "combined_critical": [0.38, 0.42, 0.46, 0.58, 0.64, 0.70, 0.88, 0.96, 1.04],
    }
    for idx, mode in enumerate(fault_modes):
        for rep, scale in enumerate(mode_scales[mode]):
            rows.extend(
                _make_progressive_episode(
                    seed=300 + idx * 30 + rep,
                    mode=mode,
                    peak_scale=scale,
                    split="train",
                    episode_id=f"ep_train_{mode}_{rep:02d}",
                    base_ts_ms=ts_cursor,
                )
            )
            ts_cursor += 120_000

    # Held-out Test: normal driving baseline (disjoint seeds 700..707)
    for i in range(8):
        sim = VehicleSensorSimulator(mode="normal", seed=700 + i)
        ep_rows = [sim.next_sample() for _ in range(50 + HORIZON_STEPS)]
        rows.extend(_stamp_episode(ep_rows, ts_cursor, "test", f"ep_test_norm_{i:02d}"))
        ts_cursor += 120_000

    # Held-out Test: parked nominal check
    rows.extend(_make_stopped_episode(820, "test", "ep_test_parked_00", ts_cursor))
    ts_cursor += 60_000

    # Held-out Test: unseen progressive fault episodes covering Medium, High, and Critical peaks
    test_scales = {
        "overheat": [0.46, 0.70, 0.98],
        "battery_drain": [0.66, 0.79, 0.98],
        "overspeed": [0.60, 0.76, 0.98],
        "low_oil_pressure": [0.67, 0.78, 0.98],
        "brake_fade": [0.59, 0.74, 0.98],
        "combined_critical": [0.43, 0.66, 1.00],
    }
    for idx, mode in enumerate(fault_modes):
        for rep, scale in enumerate(test_scales[mode]):
            rows.extend(
                _make_progressive_episode(
                    seed=900 + idx * 30 + rep,
                    mode=mode,
                    peak_scale=scale,
                    split="test",
                    episode_id=f"ep_test_{mode}_{rep:02d}",
                    base_ts_ms=ts_cursor,
                )
            )
            ts_cursor += 120_000

    df = pd.DataFrame(rows)
    df = add_episode_features(df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    df = build_dataset()
    print(f"[Dataset] Saved {len(df)} rows (horizon H={HORIZON_STEPS}) to {DEFAULT_DATASET_PATH}")
    print("[Dataset] Future-risk distribution:\n", df.groupby(["split", "future_risk_label"]).size())
