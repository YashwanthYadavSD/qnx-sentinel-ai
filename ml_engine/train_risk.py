from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.dataset_generator import DEFAULT_DATASET_PATH, HORIZON_STEPS, build_dataset
from ml_engine.features import FEATURE_COLUMNS

RISK_CLASSES = ["Low", "Medium", "High", "Critical"]
SORTED_RISK_CLASSES = sorted(RISK_CLASSES)
MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "risk_model.joblib"
METRICS_PATH = Path(__file__).resolve().parent / "reports" / "risk_metrics.json"


def _expected_calibration_error(y_true_bin: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true_bin), 1)
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        if idx == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true_bin[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def _multiclass_brier(y_true: np.ndarray, y_proba: np.ndarray, classes: List[str]) -> float:
    class_to_idx = {c: i for i, c in enumerate(classes)}
    onehot = np.zeros_like(y_proba, dtype=np.float64)
    for row_idx, label in enumerate(y_true):
        onehot[row_idx, class_to_idx[str(label)]] = 1.0
    return float(np.mean(np.sum((y_proba - onehot) ** 2, axis=1)))


def _extract_feature_importances(cal_model: CalibratedClassifierCV) -> Dict[str, float]:
    imps = []
    for cal in cal_model.calibrated_classifiers_:
        est = getattr(cal, "estimator", getattr(cal, "base_estimator", None))
        if est is not None and hasattr(est, "feature_importances_"):
            imps.append(np.asarray(est.feature_importances_, dtype=np.float64))
    if not imps:
        equal = round(1.0 / len(FEATURE_COLUMNS), 4)
        return {col: equal for col in FEATURE_COLUMNS}
    mean_imp = np.mean(imps, axis=0)
    return {
        col: round(float(val), 4)
        for col, val in sorted(zip(FEATURE_COLUMNS, mean_imp), key=lambda x: x[1], reverse=True)
    }


def train_and_evaluate(dataset_path: Path = DEFAULT_DATASET_PATH) -> Dict[str, Any]:
    if not dataset_path.exists():
        df = build_dataset(dataset_path)
    else:
        df = pd.read_csv(dataset_path)
        if "future_risk_label" not in df.columns or "current_risk_label" not in df.columns:
            df = build_dataset(dataset_path)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_train = train_df["future_risk_label"].to_numpy()
    groups_train = train_df["episode_id"].to_numpy()

    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = test_df["future_risk_label"].to_numpy()

    candidates = {
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=300,
            max_depth=16,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "ExtraTreesClassifier": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=18,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "GradientBoostingClassifier": GradientBoostingClassifier(
            n_estimators=220,
            learning_rate=0.06,
            max_depth=4,
            random_state=42,
        ),
    }

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = list(sgkf.split(X_train, y_train, groups=groups_train))

    best_name = ""
    best_estimator = None
    best_cv_macro_f1 = -1.0
    cv_selection: Dict[str, Dict[str, float]] = {}

    # Strictly select model using StratifiedGroupKFold CV on train_df (zero test-set leakage)
    for name, clf in candidates.items():
        oof_proba_sorted = cross_val_predict(clf, X_train, y_train, cv=cv_splits, method="predict_proba", n_jobs=1)
        oof_pred = np.array([SORTED_RISK_CLASSES[int(idx)] for idx in np.argmax(oof_proba_sorted, axis=1)])

        cv_acc = float(accuracy_score(y_train, oof_pred))
        cv_macro_f1 = float(f1_score(y_train, oof_pred, labels=RISK_CLASSES, average="macro", zero_division=0))
        cv_weighted_f1 = float(f1_score(y_train, oof_pred, labels=RISK_CLASSES, average="weighted", zero_division=0))
        cv_loss = float(log_loss(y_train, oof_proba_sorted, labels=SORTED_RISK_CLASSES))

        cv_selection[name] = {
            "cv_accuracy": round(cv_acc, 4),
            "cv_macro_f1": round(cv_macro_f1, 4),
            "cv_weighted_f1": round(cv_weighted_f1, 4),
            "cv_log_loss": round(cv_loss, 4),
        }
        if cv_macro_f1 > best_cv_macro_f1:
            best_cv_macro_f1 = cv_macro_f1
            best_name = name
            best_estimator = clone(clf)

    assert best_estimator is not None

    # Compare sigmoid vs isotonic calibration strictly on train_df StratifiedGroupKFold CV
    best_cal_method = "sigmoid"
    best_cal_score = -1.0
    calibration_cv_comparison: Dict[str, Dict[str, float]] = {}
    for cal_method in ("sigmoid", "isotonic"):
        cal_candidate = CalibratedClassifierCV(
            estimator=clone(best_estimator),
            method=cal_method,
            cv=3,
        )
        oof_cal_proba = cross_val_predict(
            cal_candidate, X_train, y_train, cv=cv_splits, method="predict_proba", n_jobs=1
        )
        oof_cal_pred = np.array([SORTED_RISK_CLASSES[int(idx)] for idx in np.argmax(oof_cal_proba, axis=1)])
        cal_macro_f1 = float(f1_score(y_train, oof_cal_pred, labels=RISK_CLASSES, average="macro", zero_division=0))
        cal_loss = float(log_loss(y_train, oof_cal_proba, labels=SORTED_RISK_CLASSES))
        calibration_cv_comparison[cal_method] = {
            "cv_macro_f1": round(cal_macro_f1, 4),
            "cv_log_loss": round(cal_loss, 4),
        }
        if cal_macro_f1 > best_cal_score:
            best_cal_score = cal_macro_f1
            best_cal_method = cal_method

    # Calibrate selected classifier with StratifiedGroupKFold CV splits on train_df
    calibrated_model = CalibratedClassifierCV(
        estimator=best_estimator,
        method=best_cal_method,
        cv=cv_splits,
    )
    calibrated_model.fit(X_train, y_train)

    classes_list = list(calibrated_model.classes_)
    low_idx = classes_list.index("Low")
    sorted_indices = [classes_list.index(c) for c in SORTED_RISK_CLASSES]
    display_indices = [classes_list.index(c) for c in RISK_CLASSES]

    # Held-out test evaluation
    y_proba_raw = calibrated_model.predict_proba(X_test)
    y_proba_sorted = y_proba_raw[:, sorted_indices]
    y_proba_display = y_proba_raw[:, display_indices]
    y_pred = calibrated_model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred, labels=RISK_CLASSES).tolist()
    report = classification_report(
        y_test, y_pred, labels=RISK_CLASSES, output_dict=True, zero_division=0
    )
    importances = _extract_feature_importances(calibrated_model)

    y_true_elev = (y_test != "Low").astype(int)
    p_elev = np.clip(1.0 - y_proba_raw[:, low_idx], 0.0, 1.0)
    top_conf = np.max(y_proba_raw, axis=1)
    top_correct = (y_pred == y_test).astype(int)

    multiclass_brier = _multiclass_brier(y_test, y_proba_display, RISK_CLASSES)
    elevated_brier = float(brier_score_loss(y_true_elev, p_elev))
    test_log_loss = float(log_loss(y_test, y_proba_sorted, labels=SORTED_RISK_CLASSES))
    top_ece = _expected_calibration_error(top_correct, top_conf)
    elevated_ece = _expected_calibration_error(y_true_elev, p_elev)

    # Honest pre-CRITICAL escalation evaluation (excludes samples already physically CRITICAL)
    non_crit_mask = (test_df["current_risk_label"].to_numpy() != "Critical")
    pre_y_true = y_test[non_crit_mask]
    pre_y_pred = y_pred[non_crit_mask]
    pre_p_elev = p_elev[non_crit_mask]
    pre_true_elev = (pre_y_true != "Low").astype(int)
    pre_pred_elev = (pre_y_pred != "Low").astype(int)

    pre_critical_metrics = {
        "samples": int(non_crit_mask.sum()),
        "accuracy": round(float(accuracy_score(pre_y_true, pre_y_pred)), 4),
        "macro_f1": round(float(f1_score(pre_y_true, pre_y_pred, labels=RISK_CLASSES, average="macro", zero_division=0)), 4),
        "elevated_precision": round(float(precision_score(pre_true_elev, pre_pred_elev, zero_division=0)), 4),
        "elevated_recall": round(float(recall_score(pre_true_elev, pre_pred_elev, zero_division=0)), 4),
        "elevated_roc_auc": round(float(roc_auc_score(pre_true_elev, pre_p_elev)), 4) if len(np.unique(pre_true_elev)) > 1 else None,
        "elevated_brier_score": round(float(brier_score_loss(pre_true_elev, pre_p_elev)), 4),
        "elevated_ece": round(_expected_calibration_error(pre_true_elev, pre_p_elev), 4),
    }

    nominal_df = train_df[train_df["current_risk_label"] == "Low"]
    nominal_baseline = {
        col: float(nominal_df[col].median())
        for col in FEATURE_COLUMNS
    }

    metrics = {
        "selected_model": f"{best_name}+Calibrated({best_cal_method})",
        "base_estimator": best_name,
        "model_version": "risk-clf-v2.0",
        "target_horizon_steps": HORIZON_STEPS,
        "risk_classes": RISK_CLASSES,
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, labels=RISK_CLASSES, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_test, y_pred, labels=RISK_CLASSES, average="weighted", zero_division=0)), 4),
        "calibration": {
            "method": f"{best_cal_method}_stratified_group_kfold",
            "cv_comparison": calibration_cv_comparison,
            "multiclass_brier_score": round(multiclass_brier, 4),
            "elevated_brier_score": round(elevated_brier, 4),
            "log_loss": round(test_log_loss, 4),
            "top_class_ece": round(top_ece, 4),
            "elevated_ece": round(elevated_ece, 4),
        },
        "pre_critical_escalation": pre_critical_metrics,
        "cv_selection": cv_selection,
        "model_comparison": cv_selection,
        "confusion_matrix_labels": RISK_CLASSES,
        "confusion_matrix": cm,
        "feature_importances": importances,
        "classification_report": report,
    }

    artifact = {
        "model_version": metrics["model_version"],
        "selected_model": metrics["selected_model"],
        "target_horizon_steps": HORIZON_STEPS,
        "model": calibrated_model,
        "classes": classes_list,
        "feature_columns": FEATURE_COLUMNS,
        "feature_importances": importances,
        "nominal_baseline": nominal_baseline,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    res = train_and_evaluate()
    print("[ML Risk] Training & evaluation complete.")
    print(json.dumps({
        "selected_model": res["selected_model"],
        "target_horizon_steps": res["target_horizon_steps"],
        "accuracy": res["accuracy"],
        "macro_f1": res["macro_f1"],
        "calibration": res["calibration"],
        "pre_critical_escalation": res["pre_critical_escalation"],
        "cv_selection": res["cv_selection"],
    }, indent=2))
