from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.features import FEATURE_COLUMNS, compute_feature_dict, feature_vector, is_faulted_reading, validate_sensor_reading

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "anomaly_model.joblib"


def _anchor_score(raw_anomaly: float, score_min: float, score_max: float) -> float:
    if score_min < 0.0 < score_max:
        if raw_anomaly <= 0.0:
            val = 0.5 * (raw_anomaly - score_min) / max(-score_min, 1e-6)
            return float(np.clip(val, 0.0, 0.5))
        val = 0.5 + 0.5 * (raw_anomaly / max(score_max, 1e-6))
        return float(np.clip(val, 0.5, 1.0))
    return float(np.clip((raw_anomaly - score_min) / max(score_max - score_min, 1e-6), 0.0, 1.0))


class TelemetryAnomalyDetector:
    """Thread-safe stateful IsolationForest anomaly detector with z-score feature explainability."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Anomaly model artifact not found: {model_path}")
        artifact = joblib.load(model_path)
        self.model_version: str = artifact["model_version"]
        self.scaler = artifact["scaler"]
        self.model = artifact["model"]
        self.feature_columns: List[str] = list(artifact.get("feature_columns", FEATURE_COLUMNS))
        self.baseline_stats: Dict[str, Dict[str, float]] = artifact["baseline_stats"]
        self.score_min: float = float(artifact["score_min"])
        self.score_max: float = float(artifact["score_max"])
        self._previous_reading: Optional[Dict[str, Any]] = None
        self._lock = threading.RLock()

    def reset_history(self) -> None:
        with self._lock:
            self._previous_reading = None

    def score_reading(self, reading: Dict[str, Any]) -> Dict[str, Any]:
        if is_faulted_reading(reading):
            raise ValueError("Cannot score SENSOR_FAULT reading")
        ok, reason, _ = validate_sensor_reading(reading)
        if not ok:
            raise ValueError(f"Invalid sensor reading: {reason}")

        with self._lock:
            feat_map = compute_feature_dict(reading, self._previous_reading)
            self._previous_reading = dict(reading)

        vec = feature_vector(feat_map, self.feature_columns)
        vec_scaled = self.scaler.transform(vec)

        pred = int(self.model.predict(vec_scaled)[0])
        raw_anomaly = float(-self.model.decision_function(vec_scaled)[0])
        norm_score = _anchor_score(raw_anomaly, self.score_min, self.score_max)
        anomaly_flag = pred == -1

        contributions = []
        total_abs_z = 0.0
        for col in self.feature_columns:
            val = float(feat_map[col])
            mean = self.baseline_stats[col]["mean"]
            std = self.baseline_stats[col]["std"]
            z = (val - mean) / std
            abs_z = abs(z)
            total_abs_z += abs_z
            contributions.append({
                "feature": col,
                "value": round(val, 3),
                "baseline_mean": round(mean, 3),
                "z_score": round(z, 2),
                "abs_z": abs_z,
                "direction": "high" if z >= 0 else "low",
            })

        contributions.sort(key=lambda x: x["abs_z"], reverse=True)
        top_features = []
        denom = max(total_abs_z, 1e-6)
        for item in contributions[:4]:
            top_features.append({
                "feature": item["feature"],
                "value": item["value"],
                "baseline_mean": item["baseline_mean"],
                "z_score": item["z_score"],
                "direction": item["direction"],
                "contribution_pct": round((item["abs_z"] / denom) * 100.0, 1),
            })

        if anomaly_flag:
            summary_parts = [
                f"{f['feature']} ({f['direction']}, z={f['z_score']:+.2f})"
                for f in top_features[:3]
                if abs(f["z_score"]) >= 1.5
            ]
            if not summary_parts:
                summary_parts = [f"{top_features[0]['feature']} (z={top_features[0]['z_score']:+.2f})"]
            explanation = "Statistical telemetry anomaly detected relative to normal driving baseline: " + ", ".join(summary_parts) + "."
        else:
            explanation = "Telemetry pattern aligns with learned normal driving baseline."

        return {
            "anomaly_flag": anomaly_flag,
            "anomaly_score": round(norm_score, 4),
            "raw_decision_score": round(raw_anomaly, 4),
            "anomaly_explanation": explanation,
            "top_contributing_features": top_features,
            "features": feat_map,
            "model_version": self.model_version,
        }
