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

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "risk_model.joblib"
RISK_ORDER = ["Low", "Medium", "High", "Critical"]


class PredictiveRiskAnalyzer:
    """Thread-safe calibrated predictive safety risk analyzer with local factor attribution."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Risk model artifact not found: {model_path}")
        artifact = joblib.load(model_path)
        self.model_version: str = artifact["model_version"]
        self.selected_model: str = artifact["selected_model"]
        self.horizon_steps: int = int(artifact.get("target_horizon_steps", 5))
        self.model = artifact["model"]
        self.classes: List[str] = list(artifact["classes"])
        self.feature_columns: List[str] = list(artifact.get("feature_columns", FEATURE_COLUMNS))
        self.feature_importances: Dict[str, float] = artifact["feature_importances"]
        self.nominal_baseline: Dict[str, float] = artifact.get("nominal_baseline", {})
        self._previous_reading: Optional[Dict[str, Any]] = None
        self._lock = threading.RLock()

    def reset_history(self) -> None:
        with self._lock:
            self._previous_reading = None

    def _local_attribution(
        self,
        feat_map: Dict[str, float],
        base_vec: np.ndarray,
        base_elevated_prob: float,
    ) -> List[Dict[str, Any]]:
        if not self.nominal_baseline or "Low" not in self.classes:
            return []

        low_idx = self.classes.index("Low")
        n_feats = len(self.feature_columns)
        batch = np.repeat(base_vec, n_feats, axis=0)
        for row_idx, col in enumerate(self.feature_columns):
            if col in self.nominal_baseline:
                batch[row_idx, row_idx] = float(self.nominal_baseline[col])

        probs = self.model.predict_proba(batch)
        elevated_after = np.clip(1.0 - probs[:, low_idx], 0.0, 1.0)

        factors: List[Dict[str, Any]] = []
        for idx, col in enumerate(self.feature_columns):
            val = float(feat_map[col])
            ref = float(self.nominal_baseline.get(col, val))
            impact = float(max(0.0, base_elevated_prob - float(elevated_after[idx])))
            factors.append({
                "feature": col,
                "value": round(val, 3),
                "baseline_median": round(ref, 3),
                "risk_impact": round(impact, 4),
                "direction": "high" if val >= ref else "low",
            })

        factors.sort(key=lambda x: x["risk_impact"], reverse=True)
        return factors[:4]

    def predict_reading(
        self,
        reading: Dict[str, Any],
        feat_map: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        if is_faulted_reading(reading):
            raise ValueError("Cannot predict on SENSOR_FAULT reading")
        ok, reason, _ = validate_sensor_reading(reading)
        if not ok:
            raise ValueError(f"Invalid sensor reading: {reason}")

        with self._lock:
            if feat_map is None:
                feat_map = compute_feature_dict(reading, self._previous_reading)
            self._previous_reading = dict(reading)

        vec = feature_vector(feat_map, self.feature_columns)
        probs_raw = self.model.predict_proba(vec)[0]
        class_probs = {cls: round(float(p), 4) for cls, p in zip(self.classes, probs_raw)}
        for cls in RISK_ORDER:
            class_probs.setdefault(cls, 0.0)

        predicted_level = max(RISK_ORDER, key=lambda c: class_probs[c])
        elevated_prob = round(max(0.0, min(1.0, 1.0 - class_probs.get("Low", 0.0))), 4)
        top_risk_factors = self._local_attribution(feat_map, vec, elevated_prob)

        if predicted_level == "Low":
            explanation = (
                f"Low predicted {self.horizon_steps}-step risk (Low probability {class_probs['Low'] * 100:.1f}%). "
                "Telemetry trends remain within expected operating envelope."
            )
        else:
            active_drivers = [
                f"{item['feature']} ({item['direction']}, +{item['risk_impact'] * 100:.1f}%)"
                for item in top_risk_factors[:3]
                if item["risk_impact"] >= 0.01
            ]
            driver_text = f" Primary local drivers: {', '.join(active_drivers)}." if active_drivers else ""
            explanation = (
                f"Calibrated {self.horizon_steps}-step forecast indicates {predicted_level} risk "
                f"({class_probs[predicted_level] * 100:.1f}% class confidence; "
                f"{elevated_prob * 100:.1f}% elevated-risk score).{driver_text} "
                "Statistical forecast only, distinct from deterministic QNX safety rules."
            )

        return {
            "risk_level": predicted_level,
            "risk_probability": elevated_prob,
            "predicted_class_confidence": class_probs[predicted_level],
            "class_probabilities": class_probs,
            "top_risk_factors": top_risk_factors,
            "risk_explanation": explanation,
            "selected_model": self.selected_model,
            "model_version": self.model_version,
        }
