#ifndef SENTINEL_IPC_H
#define SENTINEL_IPC_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SENTINEL_INGEST_PORT    9101
#define SENTINEL_TELEMETRY_PORT 9100

typedef enum {
    SAFETY_NORMAL       = 0,
    SAFETY_WARNING      = 1,
    SAFETY_CRITICAL     = 2,
    SAFETY_SENSOR_FAULT = 3
} SafetyLevel;

typedef enum {
    REASON_NONE              = 0,
    REASON_ENGINE_OVERHEAT   = (1u << 0),
    REASON_ENGINE_WARM       = (1u << 1),
    REASON_LOW_BATTERY       = (1u << 2),
    REASON_HIGH_BATTERY      = (1u << 3),
    REASON_OVERSPEED         = (1u << 4),
    REASON_LOW_OIL_PRESSURE  = (1u << 5),
    REASON_BRAKE_OVERHEAT    = (1u << 6),
    REASON_RPM_HIGH          = (1u << 7),
    REASON_RPM_CRITICAL      = (1u << 8)
} ReasonFlags;

typedef enum {
    FAULT_NONE          = 0,
    FAULT_MISSING_FIELD = (1u << 0),
    FAULT_NON_FINITE    = (1u << 1),
    FAULT_OUT_OF_RANGE  = (1u << 2)
} SensorFaultFlags;

typedef enum {
    SEC_NONE                    = 0,
    SEC_PROVENANCE_MISMATCH     = (1u << 0),
    SEC_PROVENANCE_INVALID_TYPE = (1u << 1)
} SecurityFlags;

typedef enum {
    MSG_TYPE_INGEST_SAMPLE = 1,
    MSG_TYPE_GET_SNAPSHOT  = 2
} SentinelMsgType;

#define PULSE_CODE_HEARTBEAT (_PULSE_CODE_MINAVAIL + 1)
#define PULSE_CODE_SHUTDOWN  (_PULSE_CODE_MINAVAIL + 2)

typedef struct {
    uint64_t sequence_id;
    uint64_t timestamp_ms;
    double   engine_temp_c;
    double   battery_voltage_v;
    double   vehicle_speed_kmh;
    double   oil_pressure_kpa;
    double   rpm;
    double   brake_temp_c;
    uint8_t  is_simulated;
    uint8_t  all_sensors_present;
    uint16_t reserved_pad;
    uint32_t ingest_fault_flags;
    uint32_t security_flags;
    char     source_tag[32];
} SensorSample;

typedef struct {
    SafetyLevel level;
    uint32_t    reason_mask;
    uint32_t    fault_mask;
    uint32_t    security_flags;
    char        level_label[16];
    char        summary[160];
} SafetyEvaluation;

typedef struct {
    uint64_t ipc_messages_processed;
    uint64_t heartbeat_pulses;
    uint64_t warning_count;
    uint64_t critical_count;
    uint64_t sensor_fault_count;
    uint64_t provenance_mismatch_count;
    uint64_t malformed_frame_count;
    uint64_t oversized_frame_count;
    uint64_t last_processing_us;
    uint64_t safety_eval_us;
    uint64_t ipc_roundtrip_us;
    uint64_t uptime_sec;
} QnxRuntimeStats;

typedef struct {
    SensorSample     sample;
    SafetyEvaluation safety;
    QnxRuntimeStats  stats;
} SentinelSnapshot;

int  qnx_ipc_start(void);
void qnx_ipc_stop(void);
int  qnx_ipc_submit_sample(const SensorSample *sample, SentinelSnapshot *out_snapshot);
int  qnx_ipc_get_latest(SentinelSnapshot *out_snapshot);
void qnx_evaluate_safety(const SensorSample *sample, SafetyEvaluation *out_eval);

#ifdef __cplusplus
}
#endif

#endif /* SENTINEL_IPC_H */
