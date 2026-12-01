# QNX Sentinel AI — System Architecture

    [sensor_simulator (Host)] --TCP :9101--> [qnx_bridge.cpp (QNX VM 192.168.56.102)]
         (or hardware CAN bridge)                  |  (strict JSON parser, 64 KiB cap)
                                           MsgSend / MsgReply + 1 Hz Timer Pulse
                                                   v
                                            [qnx_ipc_core.c (QNX Neutrino IPC)]
                                             - Plausibility & finite check -> SENSOR_FAULT
                                             - RPM >= 300 oil gating & provenance check
                                             - safety_eval_us & ipc_roundtrip_us timings
                                                   |
    [QnxTelemetryCollector] <--TCP :9100 (bounded write / slow-subscriber drop)--+
            |
      Stage 1: SQLite WAL (sensor_readings, deterministic + fault/provenance alerts)
      Stage 2: Callback-isolated SentinelMLEngine (skipped on SENSOR_FAULT / NaN)
            |
       HTTP :8000 (/api/*, /api/db/backup) & WebSocket (/ws/telemetry, 1.5s send timeout)
            v
    [XSS-Safe HiDPI 8-Language Web Dashboard]
