from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.dataset_generator import DEFAULT_DATASET_PATH, build_dataset
from ml_engine.features import ENGINE_RUNNING_RPM_FLOOR, FEATURE_COLUMNS

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "anomaly_model.joblib"
METRICS_PATH = Path(__file__).resolve().parent / "reports" / "anomaly_metrics.json"


def normalize_anomaly_scores(raw_scores: np.ndarray, score_min: float, score_max: float) -> np.ndarray:
    neg_span = max(-score_min, 1e-6)
    pos_span = max(score_max, 1e-6)
    out = np.where(
        raw_scores <= 0.0,
        0.5 * (raw_scores - score_min) / neg_span,
        0.5 + 0.5 * (raw_scores / pos_span),
    )
    return np.clip(out, 0.0, 1.0)


def train_and_evaluate(dataset_path: Path = DEFAULT_DATASET_PATH) -> Dict[str, Any]:
    if not dataset_path.exists():
        df = build_dataset(dataset_path)
    else:
        df = pd.read_csv(dataset_path)

    # Fit strictly on clean stationary normal driving episodes (exclude fault-episode precursor ramps)
    train_normal_df = df[
        (df["split"] == "train")
        & (df["episode_id"].astype(str).str.startswith("ep_train_norm_"))
        & (df["is_anomaly"] == 0)
        & (df["rpm"] >= ENGINE_RUNNING_RPM_FLOOR)
    ].reset_index(drop=True)

    # Evaluate on held-out pure normal episodes + physically faulted test samples (exclude ambiguous pre-threshold baseline)
    test_running = df[(df["split"] == "test") & (df["rpm"] >= ENGINE_RUNNING_RPM_FLOOR)]
    test_df = test_running[
        (test_running["episode_id"].astype(str).str.startswith("ep_test_norm_"))
        | (test_running["is_anomaly"] == 1)
    ].reset_index(drop=True)

    X_train_normal = train_normal_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = test_df["is_anomaly"].to_numpy(dtype=int)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_normal)
    X_test_scaled = scaler.transform(X_test)

    iso = IsolationForest(
        n_estimators=250,
        max_samples="auto",
        contamination=0.03,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_train_scaled)

    train_raw = -iso.decision_function(X_train_scaled)
    score_min = float(min(np.percentile(train_raw, 1), -0.02))
    score_max = float(max(0.22, abs(score_min) * 1.4))

    raw_preds = iso.predict(X_test_scaled)
    y_pred = np.where(raw_preds == -1, 1, 0)
    test_raw_scores = -iso.decision_function(X_test_scaled)
    test_norm_scores = normalize_anomaly_scores(test_raw_scores, score_min, score_max)

    cm = confusion_matrix(y_test, y_pred).tolist()
    metrics = {
        "model_type": "IsolationForest + StandardScaler",
        "model_version": "anomaly-iforest-v2.0",
        "trained_exclusively_on_normal": True,
        "score_boundary_anchor": 0.5,
        "score_min": round(score_min, 6),
        "score_max": round(score_max, 6),
        "train_normal_samples": int(len(train_normal_df)),
        "test_total_samples": int(len(test_df)),
        "test_normal_samples": int((y_test == 0).sum()),
        "test_anomaly_samples": int((y_test == 1).sum()),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_norm_scores)), 4),
        "confusion_matrix": cm,
        "feature_columns": FEATURE_COLUMNS,
        "classification_report": classification_report(
            y_test, y_pred, target_names=["normal", "anomaly"], output_dict=True
        ),
    }

    baseline_stats = {
        col: {
            "mean": float(train_normal_df[col].mean()),
            "std": float(max(train_normal_df[col].std(ddof=1), 1e-3)),
        }
        for col in FEATURE_COLUMNS
    }

    artifact = {
        "model_version": metrics["model_version"],
        "scaler": scaler,
        "model": iso,
        "feature_columns": FEATURE_COLUMNS,
        "baseline_stats": baseline_stats,
        "score_min": score_min,
        "score_max": score_max,
        "score_boundary_anchor": 0.5,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    res = train_and_evaluate()
    print("[ML Anomaly] Training & evaluation complete.")
    print(json.dumps({
        k: res[k] for k in (
            "model_type",
            "model_version",
            "score_boundary_anchor",
            "train_normal_samples",
            "test_total_samples",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "confusion_matrix",
        )
    }, indent=2))
