from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

BASE_SENSORS: List[str] = [
    "engine_temp_c",
    "battery_voltage_v",
    "vehicle_speed_kmh",
    "oil_pressure_kpa",
    "rpm",
    "brake_temp_c",
]

SENSOR_PLAUSIBILITY_BOUNDS: Dict[str, Tuple[float, float]] = {
    "engine_temp_c": (-40.0, 200.0),
    "battery_voltage_v": (0.0, 24.0),
    "vehicle_speed_kmh": (0.0, 350.0),
    "oil_pressure_kpa": (0.0, 1000.0),
    "rpm": (0.0, 12000.0),
    "brake_temp_c": (-40.0, 1000.0),
}

FEATURE_COLUMNS: List[str] = [
    "engine_temp_c",
    "battery_voltage_v",
    "vehicle_speed_kmh",
    "oil_pressure_kpa",
    "rpm",
    "brake_temp_c",
    "delta_engine_temp_c",
    "delta_battery_voltage_v",
    "delta_brake_temp_c",
    "delta_oil_pressure_kpa",
    "oil_per_krpm",
    "thermal_load_index",
]

MAX_DELTA_GAP_MS = 5000.0
ENGINE_RUNNING_RPM_FLOOR = 300.0


def _coerce_finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def validate_sensor_reading(reading: Dict[str, Any]) -> Tuple[bool, str, Dict[str, float]]:
    if not isinstance(reading, dict):
        return False, "reading_not_dict", {}

    parsed: Dict[str, float] = {}
    for key in BASE_SENSORS:
        if key not in reading:
            return False, f"missing_{key}", {}
        num = _coerce_finite_float(reading[key])
        if num is None:
            return False, f"non_finite_{key}", {}
        lo, hi = SENSOR_PLAUSIBILITY_BOUNDS[key]
        if num < lo or num > hi:
            return False, f"out_of_range_{key}", {}
        parsed[key] = num

    return True, "ok", parsed


def is_faulted_reading(reading: Dict[str, Any]) -> bool:
    if not isinstance(reading, dict):
        return True
    if str(reading.get("rule_safety_level", "")).upper() == "SENSOR_FAULT":
        return True
    try:
        if int(reading.get("rule_fault_mask", 0) or 0) != 0:
            return True
    except (TypeError, ValueError):
        return True
    return False


def _gap_allows_delta(current: Dict[str, Any], previous: Optional[Dict[str, Any]]) -> Tuple[bool, float]:
    if previous is None or is_faulted_reading(previous):
        return False, 1.0

    prev_ok, _, _ = validate_sensor_reading(previous)
    if not prev_ok:
        return False, 1.0

    curr_seq = _coerce_finite_float(current.get("sequence_id"))
    prev_seq = _coerce_finite_float(previous.get("sequence_id"))
    if curr_seq is not None and prev_seq is not None and curr_seq <= prev_seq:
        return False, 1.0

    curr_ts = _coerce_finite_float(current.get("timestamp_ms"))
    prev_ts = _coerce_finite_float(previous.get("timestamp_ms"))
    if curr_ts is not None and prev_ts is not None:
        dt_ms = curr_ts - prev_ts
        if dt_ms < 0.0 or dt_ms > MAX_DELTA_GAP_MS:
            return False, 1.0
        if dt_ms >= 250.0:
            scale = 1000.0 / max(500.0, min(dt_ms, MAX_DELTA_GAP_MS))
            return True, scale

    return True, 1.0


def compute_feature_dict(
    current: Dict[str, Any],
    previous: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    ok, reason, vals = validate_sensor_reading(current)
    if not ok:
        raise ValueError(f"Invalid sensor reading: {reason}")

    eng_t = vals["engine_temp_c"]
    batt_v = vals["battery_voltage_v"]
    spd = vals["vehicle_speed_kmh"]
    oil = vals["oil_pressure_kpa"]
    rpm = vals["rpm"]
    brk_t = vals["brake_temp_c"]

    allow_delta, scale = _gap_allows_delta(current, previous)
    if allow_delta and previous is not None:
        d_eng = (eng_t - float(previous["engine_temp_c"])) * scale
        d_batt = (batt_v - float(previous["battery_voltage_v"])) * scale
        d_brk = (brk_t - float(previous["brake_temp_c"])) * scale
        d_oil = (oil - float(previous["oil_pressure_kpa"])) * scale
    else:
        d_eng = 0.0
        d_batt = 0.0
        d_brk = 0.0
        d_oil = 0.0

    if rpm < ENGINE_RUNNING_RPM_FLOOR:
        oil_per_krpm = 0.0
    else:
        oil_per_krpm = oil / max(rpm / 1000.0, 0.5)

    thermal_load = (eng_t - 85.0) * 0.6 + (brk_t - 140.0) * 0.4

    return {
        "engine_temp_c": eng_t,
        "battery_voltage_v": batt_v,
        "vehicle_speed_kmh": spd,
        "oil_pressure_kpa": oil,
        "rpm": rpm,
        "brake_temp_c": brk_t,
        "delta_engine_temp_c": round(d_eng, 4),
        "delta_battery_voltage_v": round(d_batt, 4),
        "delta_brake_temp_c": round(d_brk, 4),
        "delta_oil_pressure_kpa": round(d_oil, 4),
        "oil_per_krpm": round(oil_per_krpm, 4),
        "thermal_load_index": round(thermal_load, 4),
    }


def add_episode_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    grp = out.groupby("episode_id", sort=False)
    out["delta_engine_temp_c"] = grp["engine_temp_c"].diff().fillna(0.0)
    out["delta_battery_voltage_v"] = grp["battery_voltage_v"].diff().fillna(0.0)
    out["delta_brake_temp_c"] = grp["brake_temp_c"].diff().fillna(0.0)
    out["delta_oil_pressure_kpa"] = grp["oil_pressure_kpa"].diff().fillna(0.0)

    if "timestamp_ms" in out.columns:
        dt_ms = grp["timestamp_ms"].diff().fillna(1000.0)
        valid_gap = (dt_ms >= 0.0) & (dt_ms <= MAX_DELTA_GAP_MS)
        for col in (
            "delta_engine_temp_c",
            "delta_battery_voltage_v",
            "delta_brake_temp_c",
            "delta_oil_pressure_kpa",
        ):
            out[col] = np.where(valid_gap, out[col], 0.0)

    rpm_arr = out["rpm"].to_numpy(dtype=np.float64)
    oil_arr = out["oil_pressure_kpa"].to_numpy(dtype=np.float64)
    krpm = np.maximum(rpm_arr / 1000.0, 0.5)
    out["oil_per_krpm"] = np.where(rpm_arr < ENGINE_RUNNING_RPM_FLOOR, 0.0, oil_arr / krpm)
    out["thermal_load_index"] = (
        (out["engine_temp_c"].to_numpy(dtype=np.float64) - 85.0) * 0.6
        + (out["brake_temp_c"].to_numpy(dtype=np.float64) - 140.0) * 0.4
    )
    return out


def feature_vector(feature_map: Dict[str, float], columns: Sequence[str] = FEATURE_COLUMNS) -> np.ndarray:
    return np.array([[float(feature_map[c]) for c in columns]], dtype=np.float64)
