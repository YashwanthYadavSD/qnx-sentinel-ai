from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.anomaly_detector import TelemetryAnomalyDetector
from ml_engine.features import is_faulted_reading, validate_sensor_reading
from ml_engine.risk_predictor import PredictiveRiskAnalyzer


class SentinelMLEngine:
    """Thread-safe real-time ML inference engine with SENSOR_FAULT and input validation guards."""

    def __init__(self) -> None:
        self.anomaly_detector = TelemetryAnomalyDetector()
        self.risk_analyzer = PredictiveRiskAnalyzer()
        self._lock = threading.RLock()

    def reset_history(self) -> None:
        with self._lock:
            self.anomaly_detector.reset_history()
            self.risk_analyzer.reset_history()

    def _skipped_result(self, reason: str) -> Dict[str, Any]:
        return {
            "ml_skipped": True,
            "ml_skip_reason": reason,
            "anomaly_flag": False,
            "anomaly_score": 0.0,
            "anomaly_explanation": f"ML inference skipped ({reason}); detector state preserved.",
            "top_contributing_features": [],
            "top_risk_factors": [],
            "risk_level": "Unknown",
            "risk_probability": 0.0,
            "predicted_class_confidence": 0.0,
            "class_probabilities": {"Low": 0.0, "Medium": 0.0, "High": 0.0, "Critical": 0.0},
            "risk_explanation": f"Predictive risk estimation skipped ({reason}); deterministic QNX fault handling active.",
            "model_version": f"{self.anomaly_detector.model_version}+{self.risk_analyzer.model_version}",
            "selected_risk_model": self.risk_analyzer.selected_model,
        }

    def analyze(self, reading: Dict[str, Any]) -> Dict[str, Any]:
        if is_faulted_reading(reading):
            return self._skipped_result("sensor_fault_packet")

        ok, reason, _ = validate_sensor_reading(reading)
        if not ok:
            return self._skipped_result(reason)

        with self._lock:
            anom = self.anomaly_detector.score_reading(reading)
            risk = self.risk_analyzer.predict_reading(reading, feat_map=anom["features"])

        return {
            "ml_skipped": False,
            "ml_skip_reason": None,
            "anomaly_flag": anom["anomaly_flag"],
            "anomaly_score": anom["anomaly_score"],
            "anomaly_explanation": anom["anomaly_explanation"],
            "top_contributing_features": anom["top_contributing_features"],
            "top_risk_factors": risk.get("top_risk_factors", []),
            "risk_level": risk["risk_level"],
            "risk_probability": risk["risk_probability"],
            "predicted_class_confidence": risk["predicted_class_confidence"],
            "class_probabilities": risk["class_probabilities"],
            "risk_explanation": risk["risk_explanation"],
            "model_version": f"{anom['model_version']}+{risk['model_version']}",
            "selected_risk_model": risk["selected_model"],
        }
