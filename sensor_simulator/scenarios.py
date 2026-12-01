from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, asdict
from typing import Dict, Any

SCENARIO_MODES = (
    "normal",
    "overheat",
    "battery_drain",
    "overspeed",
    "low_oil_pressure",
    "brake_fade",
    "combined_critical",
    "mixed_cycle",
)

FAULT_KINDS = (
    "nan_engine_temp",
    "out_of_range_temp",
    "negative_rpm",
    "missing_oil_pressure",
    "provenance_mismatch",
)


@dataclass
class VehicleState:
    sequence_id: int = 0
    engine_temp_c: float = 86.0
    battery_voltage_v: float = 13.85
    vehicle_speed_kmh: float = 55.0
    oil_pressure_kpa: float = 315.0
    rpm: float = 2100.0
    brake_temp_c: float = 135.0


class VehicleSensorSimulator:
    """Physics-coupled automotive sensor simulator with controlled fault injection."""

    def __init__(self, mode: str = "normal", seed: int | None = None) -> None:
        if mode not in SCENARIO_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from: {', '.join(SCENARIO_MODES)}")
        self.mode = mode
        self.rng = random.Random(seed)
        self.state = VehicleState()
        self._tick = 0

    def set_mode(self, mode: str) -> None:
        if mode not in SCENARIO_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from: {', '.join(SCENARIO_MODES)}")
        self.mode = mode
        self._tick = 0

    @staticmethod
    def _approach(current: float, target: float, rate: float) -> float:
        return current + (target - current) * rate

    def _effective_mode(self) -> tuple[str, int]:
        if self.mode != "mixed_cycle":
            return self.mode, self._tick

        # 24-step repeating showcase: normal -> overheat -> normal -> battery_drain -> brake_fade -> combined_critical
        phase = self._tick % 24
        if phase < 5:
            return "normal", phase
        if phase < 10:
            return "overheat", phase - 5
        if phase < 13:
            return "normal", phase - 10
        if phase < 17:
            return "battery_drain", phase - 13
        if phase < 21:
            return "brake_fade", phase - 17
        return "combined_critical", phase - 21

    def next_sample(self) -> Dict[str, Any]:
        s = self.state
        s.sequence_id += 1
        active_mode, phase_tick = self._effective_mode()

        # Baseline driving wave (urban + highway cruise variation)
        cruise_wave = math.sin(self._tick * 0.35)
        target_speed = 64.0 + 18.0 * cruise_wave
        target_rpm = 1950.0 + (target_speed * 14.5)
        target_engine_temp = 88.5 + (target_speed - 60.0) * 0.08
        target_battery_v = 13.82
        target_oil_kpa = 295.0 + (target_rpm - 2000.0) * 0.025
        target_brake_temp = 145.0 + max(0.0, -cruise_wave) * 45.0

        # Controlled fault profiles (smoothly transition Normal -> Warning -> Critical)
        severity = min(1.0, (phase_tick + 1) / 4.0)

        if active_mode == "overheat":
            target_engine_temp = 96.0 + 22.0 * severity
            target_oil_kpa = 260.0 - 55.0 * severity
        elif active_mode == "battery_drain":
            target_battery_v = 12.6 - 1.65 * severity
        elif active_mode == "overspeed":
            target_speed = 105.0 + 42.0 * severity
            target_rpm = 3800.0 + 1950.0 * severity
            target_engine_temp = 96.0 + 10.0 * severity
            target_brake_temp = 240.0 + 95.0 * severity
        elif active_mode == "low_oil_pressure":
            target_oil_kpa = 215.0 - 105.0 * severity
            target_engine_temp = 95.0 + 11.0 * severity
        elif active_mode == "brake_fade":
            target_speed = 92.0 - 18.0 * severity
            target_brake_temp = 275.0 + 175.0 * severity
        elif active_mode == "combined_critical":
            target_speed = 122.0 + 24.0 * severity
            target_rpm = 4600.0 + 1100.0 * severity
            target_engine_temp = 104.0 + 14.0 * severity
            target_battery_v = 12.1 - 1.1 * severity
            target_oil_kpa = 180.0 - 70.0 * severity
            target_brake_temp = 340.0 + 115.0 * severity

        # Smooth thermal/mechanical inertia + realistic sensor noise
        s.vehicle_speed_kmh = max(0.0, self._approach(s.vehicle_speed_kmh, target_speed, 0.55) + self.rng.gauss(0.0, 1.2))
        s.rpm = max(750.0, self._approach(s.rpm, target_rpm, 0.55) + self.rng.gauss(0.0, 45.0))
        s.engine_temp_c = self._approach(s.engine_temp_c, target_engine_temp, 0.45) + self.rng.gauss(0.0, 0.35)
        s.battery_voltage_v = max(9.5, self._approach(s.battery_voltage_v, target_battery_v, 0.50) + self.rng.gauss(0.0, 0.04))
        s.oil_pressure_kpa = max(60.0, self._approach(s.oil_pressure_kpa, target_oil_kpa, 0.50) + self.rng.gauss(0.0, 3.5))
        s.brake_temp_c = max(25.0, self._approach(s.brake_temp_c, target_brake_temp, 0.48) + self.rng.gauss(0.0, 2.5))

        self._tick += 1

        return {
            "sequence_id": s.sequence_id,
            "timestamp_ms": int(time.time() * 1000),
            "is_simulated": True,
            "source_tag": f"sim_{active_mode}",
            "engine_temp_c": round(s.engine_temp_c, 2),
            "battery_voltage_v": round(s.battery_voltage_v, 2),
            "vehicle_speed_kmh": round(s.vehicle_speed_kmh, 2),
            "oil_pressure_kpa": round(s.oil_pressure_kpa, 2),
            "rpm": round(s.rpm, 1),
            "brake_temp_c": round(s.brake_temp_c, 2),
        }

    def next_fault_sample(self, fault_kind: str = "out_of_range_temp") -> Dict[str, Any]:
        """Opt-in fault-injection sample for SENSOR_FAULT and provenance drill testing."""
        if fault_kind not in FAULT_KINDS:
            raise ValueError(f"Unsupported fault_kind '{fault_kind}'. Choose from: {', '.join(FAULT_KINDS)}")
        sample = self.next_sample()
        if fault_kind == "nan_engine_temp":
            sample["engine_temp_c"] = "NaN"
        elif fault_kind == "out_of_range_temp":
            sample["engine_temp_c"] = 250.0
        elif fault_kind == "negative_rpm":
            sample["rpm"] = -120.0
        elif fault_kind == "missing_oil_pressure":
            sample.pop("oil_pressure_kpa", None)
        elif fault_kind == "provenance_mismatch":
            sample["is_simulated"] = False
            sample["source_tag"] = "sim_spoof_drill"
        return sample

    def snapshot_state(self) -> Dict[str, Any]:
        return asdict(self.state)
