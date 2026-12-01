# QNX Sentinel AI — Evaluation & Calibration Report

## 1. Synthetic Corpus & Leak-Free Protocol
- **Dataset:** `4,337` labeled frames (`3,292` train / `1,045` held-out test across disjoint episodes/seeds).
- **Prediction Horizon:** `H = 5` steps lookahead (`future_risk_label`, `future_is_elevated`) on progressive multi-cadence ramps plus parked (`rpm = 0, oil = 0`) episodes.
- **Temporal Integrity:** Gap-aware delta calculation resets `delta_*` to `0.0` when `dt_ms > 5000 ms`, `sequence_id <= prev`, or previous sample was faulted.
- **Features (12):** 6 raw channels + 4 temporal deltas + `oil_per_krpm` (`0.0` when `rpm < 300`) + `thermal_load_index`.

## 2. Anomaly Detection (`anomaly-iforest-v2.0`)
- **Model:** `IsolationForest(n_estimators=250, contamination=0.03) + StandardScaler` trained exclusively on clean stationary nominal samples (`1,320` rows); scores anchored at `0.50` on the decision boundary.
- **Held-Out Test (`728` samples: `400` normal, `328` physical anomaly):**
  - **ROC-AUC:** `0.9997` | **Precision:** `0.9591` | **Recall:** `1.0000` | **F1:** `0.9791`
  - **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[386, 14], [0, 328]]`

## 3. Predictive Risk Classifier (`risk-clf-v2.0`)
- **Train-Only `StratifiedGroupKFold (5-fold)` Macro-F1 Selection:**
  - `ExtraTreesClassifier`: **`0.8362`** (winner) | `RandomForestClassifier`: `0.7918` | `GradientBoostingClassifier`: `0.7830`
- **Selected Model:** `ExtraTreesClassifier + Calibrated(sigmoid)` (`cv_macro_f1` sigmoid `0.7814` vs isotonic `0.7293`).
- **Held-Out Test (`1,045` samples):**
  - **Accuracy:** `0.9541` | **Macro-F1:** `0.9222` | **Weighted-F1:** `0.9539`
  - **Calibration:** `Log Loss = 0.1512`, `Multiclass Brier = 0.0714`, `Elevated Brier = 0.0077`, `Top-Class ECE = 0.0389`, `Elevated ECE = 0.0296`
  - **Pre-CRITICAL Escalation (`958` non-critical rows):** `Accuracy = 0.9499`, `Macro-F1 = 0.8678`, `Elevated Precision = 0.9908`, `Elevated Recall = 0.9789`, `Elevated ROC-AUC = 0.9984`, `Elevated ECE = 0.0316`
  - **Confusion Matrix (`[Low, Medium, High, Critical]`):** `[[624, 3, 0, 0], [7, 152, 3, 0], [0, 21, 116, 2], [0, 1, 11, 105]]`

## 4. QNX OS 8.0 Safety Core Observations
- Single-frame native C/C++ telemetry verification (`x86_64` QNX Neutrino VM): `safety_eval_us = 1 us`, `ipc_roundtrip_us = 114 us` (`PHASE2_DIRECT_OK` + live dashboard check).
- **Synthetic Limitation:** All ML metrics reflect physics-coupled synthetic episodes; live vehicle fleet deployment requires domain calibration on real bus recordings.
