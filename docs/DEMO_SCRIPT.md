# QNX Sentinel AI — Live Demo Script (< 3 Minutes)

1. **Launch:** Run `.\scripts\start_sentinel.ps1` and open `http://127.0.0.1:8000`.
2. **Verify QNX Core (0:00–0:30):** Point out `SIMULATED TELEMETRY`, `QNX 8.0: LIVE`, `WS: CONNECTED`, microsecond `IPC Latency`, `Rule Eval` (`safety_eval_us`), `IPC RTT` (`ipc_roundtrip_us`), live `Heartbeats`, and `/data` disk free space.
3. **Fault Progression (0:30–1:15):** Select `Mixed Cycle (Demo Showcase)` and click **Start Stream** to watch deterministic QNX status escalate `NORMAL` -> `WARNING` -> `CRITICAL` cleanly alongside HiDPI multi-sensor traces.
4. **Calibrated ML Early Warning (1:15–2:00):** Highlight `IsolationForest` (`anomaly-iforest-v2.0`) anomaly score (`0.50` decision boundary), calibrated `ExtraTreesClassifier+Calibrated(sigmoid)` `H=5` lookahead risk probabilities, and z-score top risk factors.
5. **Sensor Fault Bypass Drill (2:00–2:20):** Run `.\.venv\Scripts\python.exe .\sensor_simulator\simulator.py --count 5 --fault-every 3 --fault-kind out_of_range_temp` to show deterministic `SENSOR FAULT` highlighting and clean ML bypass (`SKIPPED` without polluting DB history).
6. **Multilingual & Audit Export (2:20–2:45):** Switch across all 8 languages (`en`, `hi`, `kn`, `te`, `ta`, `ml`, `mr`, `bn`) without page reload, then click **Export Report**.
