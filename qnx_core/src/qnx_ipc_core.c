#include "sentinel_ipc.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/netmgr.h>
#include <sys/neutrino.h>
#include <sys/siginfo.h>
#include <time.h>

typedef struct {
    uint16_t     type;
    uint16_t     reserved;
    SensorSample sample;
} SentinelIpcRequest;

typedef struct {
    int32_t          status;
    SentinelSnapshot snapshot;
} SentinelIpcReply;

static int                      g_chid              = -1;
static int                      g_coid              = -1;
static int                      g_timer_coid        = -1;
static timer_t                  g_timer_id;
static int                      g_timer_ready       = 0;
static pthread_t                g_ipc_thread;
static volatile sig_atomic_t    g_running           = 0;
static uint64_t                 g_start_ns          = 0;
static pthread_mutex_t          g_state_lock        = PTHREAD_MUTEX_INITIALIZER;
static SentinelSnapshot         g_latest;
static pthread_mutex_t          g_rtt_lock          = PTHREAD_MUTEX_INITIALIZER;
static uint64_t                 g_last_roundtrip_us = 0;

static uint64_t monotonic_ns(void) {
    uint64_t now_ns = 0;
    ClockTime(CLOCK_MONOTONIC, NULL, &now_ns);
    return now_ns;
}

static void append_reason(char *buf, size_t cap, const char *text) {
    size_t len = strlen(buf);
    if (len > 0 && len + 2 < cap) {
        snprintf(buf + len, cap - len, ", %s", text);
    } else if (len == 0) {
        snprintf(buf, cap, "%s", text);
    }
}

static void cleanup_ipc_resources(void) {
    if (g_timer_ready) {
        timer_delete(g_timer_id);
        g_timer_ready = 0;
    }
    if (g_coid != -1) {
        ConnectDetach(g_coid);
        g_coid = -1;
    }
    if (g_timer_coid != -1) {
        ConnectDetach(g_timer_coid);
        g_timer_coid = -1;
    }
    if (g_chid != -1) {
        ChannelDestroy(g_chid);
        g_chid = -1;
    }
}

void qnx_evaluate_safety(const SensorSample *s, SafetyEvaluation *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->level = SAFETY_NORMAL;
    out->reason_mask = REASON_NONE;

    if (!s) {
        out->level = SAFETY_SENSOR_FAULT;
        out->fault_mask = FAULT_MISSING_FIELD;
        snprintf(out->level_label, sizeof(out->level_label), "SENSOR_FAULT");
        snprintf(out->summary, sizeof(out->summary), "sensor_fault_missing_field");
        return;
    }

    out->fault_mask = s->ingest_fault_flags;
    out->security_flags = s->security_flags;

    if (!s->all_sensors_present) {
        out->fault_mask |= FAULT_MISSING_FIELD;
    }

    int all_finite =
        isfinite(s->engine_temp_c) &&
        isfinite(s->battery_voltage_v) &&
        isfinite(s->vehicle_speed_kmh) &&
        isfinite(s->oil_pressure_kpa) &&
        isfinite(s->rpm) &&
        isfinite(s->brake_temp_c);

    if (!all_finite) {
        out->fault_mask |= FAULT_NON_FINITE;
    } else {
        if (s->engine_temp_c < -40.0 || s->engine_temp_c > 200.0 ||
            s->battery_voltage_v < 0.0 || s->battery_voltage_v > 24.0 ||
            s->vehicle_speed_kmh < 0.0 || s->vehicle_speed_kmh > 350.0 ||
            s->oil_pressure_kpa < 0.0 || s->oil_pressure_kpa > 1000.0 ||
            s->rpm < 0.0 || s->rpm > 12000.0 ||
            s->brake_temp_c < -40.0 || s->brake_temp_c > 1000.0) {
            out->fault_mask |= FAULT_OUT_OF_RANGE;
        }
    }

    if (out->fault_mask != FAULT_NONE) {
        out->level = SAFETY_SENSOR_FAULT;
        out->reason_mask = REASON_NONE;
        snprintf(out->level_label, sizeof(out->level_label), "SENSOR_FAULT");
        if (out->fault_mask & FAULT_MISSING_FIELD) {
            append_reason(out->summary, sizeof(out->summary), "sensor_fault_missing_field");
        }
        if (out->fault_mask & FAULT_NON_FINITE) {
            append_reason(out->summary, sizeof(out->summary), "sensor_fault_non_finite");
        }
        if (out->fault_mask & FAULT_OUT_OF_RANGE) {
            append_reason(out->summary, sizeof(out->summary), "sensor_fault_out_of_range");
        }
        return;
    }

    /* Deterministic QNX physical safety rules (separate from ML predictions & provenance) */
    if (s->engine_temp_c >= 110.0) {
        out->level = SAFETY_CRITICAL;
        out->reason_mask |= REASON_ENGINE_OVERHEAT;
        append_reason(out->summary, sizeof(out->summary), "engine_temp_critical");
    } else if (s->engine_temp_c >= 98.0) {
        if (out->level < SAFETY_WARNING) out->level = SAFETY_WARNING;
        out->reason_mask |= REASON_ENGINE_WARM;
        append_reason(out->summary, sizeof(out->summary), "engine_temp_high");
    }

    if (s->battery_voltage_v <= 11.4) {
        out->level = SAFETY_CRITICAL;
        out->reason_mask |= REASON_LOW_BATTERY;
        append_reason(out->summary, sizeof(out->summary), "battery_voltage_critical_low");
    } else if (s->battery_voltage_v < 12.1) {
        if (out->level < SAFETY_WARNING) out->level = SAFETY_WARNING;
        out->reason_mask |= REASON_LOW_BATTERY;
        append_reason(out->summary, sizeof(out->summary), "battery_voltage_low");
    } else if (s->battery_voltage_v >= 15.2) {
        if (out->level < SAFETY_WARNING) out->level = SAFETY_WARNING;
        out->reason_mask |= REASON_HIGH_BATTERY;
        append_reason(out->summary, sizeof(out->summary), "battery_overvoltage");
    }

    if (s->vehicle_speed_kmh >= 135.0) {
        out->level = SAFETY_CRITICAL;
        out->reason_mask |= REASON_OVERSPEED;
        append_reason(out->summary, sizeof(out->summary), "overspeed_critical");
    } else if (s->vehicle_speed_kmh >= 110.0) {
        if (out->level < SAFETY_WARNING) out->level = SAFETY_WARNING;
        out->reason_mask |= REASON_OVERSPEED;
        append_reason(out->summary, sizeof(out->summary), "overspeed_warning");
    }

    /* Engine-running oil pressure check (scenarios.py running idle floor = 750 RPM) */
    if (s->rpm >= 300.0) {
        if (s->oil_pressure_kpa <= 130.0) {
            out->level = SAFETY_CRITICAL;
            out->reason_mask |= REASON_LOW_OIL_PRESSURE;
            append_reason(out->summary, sizeof(out->summary), "oil_pressure_critical_low");
        } else if (s->oil_pressure_kpa < 180.0) {
            if (out->level < SAFETY_WARNING) out->level = SAFETY_WARNING;
            out->reason_mask |= REASON_LOW_OIL_PRESSURE;
            append_reason(out->summary, sizeof(out->summary), "oil_pressure_low");
        }
    }

    if (s->rpm >= 5200.0) {
        out->level = SAFETY_CRITICAL;
        out->reason_mask |= REASON_RPM_CRITICAL;
        append_reason(out->summary, sizeof(out->summary), "rpm_critical_high");
    } else if (s->rpm >= 4000.0) {
        if (out->level < SAFETY_WARNING) out->level = SAFETY_WARNING;
        out->reason_mask |= REASON_RPM_HIGH;
        append_reason(out->summary, sizeof(out->summary), "rpm_high");
    }

    if (s->brake_temp_c >= 420.0) {
        out->level = SAFETY_CRITICAL;
        out->reason_mask |= REASON_BRAKE_OVERHEAT;
        append_reason(out->summary, sizeof(out->summary), "brake_overheat_critical");
    } else if (s->brake_temp_c >= 320.0) {
        if (out->level < SAFETY_WARNING) out->level = SAFETY_WARNING;
        out->reason_mask |= REASON_BRAKE_OVERHEAT;
        append_reason(out->summary, sizeof(out->summary), "brake_temp_high");
    }

    switch (out->level) {
        case SAFETY_CRITICAL:
            snprintf(out->level_label, sizeof(out->level_label), "CRITICAL");
            break;
        case SAFETY_WARNING:
            snprintf(out->level_label, sizeof(out->level_label), "WARNING");
            break;
        case SAFETY_SENSOR_FAULT:
            snprintf(out->level_label, sizeof(out->level_label), "SENSOR_FAULT");
            break;
        case SAFETY_NORMAL:
        default:
            snprintf(out->level_label, sizeof(out->level_label), "NORMAL");
            snprintf(out->summary, sizeof(out->summary), "all_sensors_within_nominal_limits");
            break;
    }
}

static void *ipc_server_loop(void *arg) {
    (void)arg;
    union {
        struct _pulse      pulse;
        SentinelIpcRequest req;
    } msg_buf;

    while (g_running) {
        int rcvid = MsgReceive(g_chid, &msg_buf, sizeof(msg_buf), NULL);
        if (rcvid == -1) {
            if (errno == EINTR) continue;
            break;
        }

        if (rcvid == 0) {
            if (msg_buf.pulse.code == PULSE_CODE_HEARTBEAT) {
                uint64_t now_ns = monotonic_ns();
                pthread_mutex_lock(&g_state_lock);
                g_latest.stats.heartbeat_pulses++;
                g_latest.stats.uptime_sec = (now_ns >= g_start_ns) ? ((now_ns - g_start_ns) / 1000000000ULL) : 0ULL;
                pthread_mutex_unlock(&g_state_lock);
            } else if (msg_buf.pulse.code == PULSE_CODE_SHUTDOWN) {
                break;
            } else if (msg_buf.pulse.code == _PULSE_CODE_DISCONNECT) {
                ConnectDetach(msg_buf.pulse.scoid);
            }
            continue;
        }

        SentinelIpcReply rep;
        memset(&rep, 0, sizeof(rep));

        if (msg_buf.req.type == MSG_TYPE_INGEST_SAMPLE) {
            uint64_t t0 = monotonic_ns();
            SafetyEvaluation eval;
            qnx_evaluate_safety(&msg_buf.req.sample, &eval);
            uint64_t t1 = monotonic_ns();
            uint64_t eval_us = (t1 >= t0) ? ((t1 - t0) / 1000ULL) : 0ULL;

            pthread_mutex_lock(&g_state_lock);
            g_latest.sample = msg_buf.req.sample;
            g_latest.safety = eval;
            g_latest.stats.ipc_messages_processed++;
            g_latest.stats.safety_eval_us = eval_us;
            g_latest.stats.last_processing_us = eval_us;
            g_latest.stats.uptime_sec = (t1 >= g_start_ns) ? ((t1 - g_start_ns) / 1000000000ULL) : 0ULL;
            switch (eval.level) {
                case SAFETY_WARNING:
                    g_latest.stats.warning_count++;
                    break;
                case SAFETY_CRITICAL:
                    g_latest.stats.critical_count++;
                    break;
                case SAFETY_SENSOR_FAULT:
                    g_latest.stats.sensor_fault_count++;
                    break;
                case SAFETY_NORMAL:
                default:
                    break;
            }
            if (eval.security_flags != SEC_NONE) {
                g_latest.stats.provenance_mismatch_count++;
            }
            rep.status = 0;
            rep.snapshot = g_latest;
            pthread_mutex_unlock(&g_state_lock);

            MsgReply(rcvid, EOK, &rep, sizeof(rep));
        } else if (msg_buf.req.type == MSG_TYPE_GET_SNAPSHOT) {
            uint64_t now_ns = monotonic_ns();
            pthread_mutex_lock(&g_state_lock);
            g_latest.stats.uptime_sec = (now_ns >= g_start_ns) ? ((now_ns - g_start_ns) / 1000000000ULL) : 0ULL;
            rep.status = 0;
            rep.snapshot = g_latest;
            pthread_mutex_unlock(&g_state_lock);

            MsgReply(rcvid, EOK, &rep, sizeof(rep));
        } else {
            MsgError(rcvid, ENOSYS);
        }
    }
    return NULL;
}

int qnx_ipc_start(void) {
    memset(&g_latest, 0, sizeof(g_latest));
    g_latest.safety.level = SAFETY_NORMAL;
    snprintf(g_latest.safety.level_label, sizeof(g_latest.safety.level_label), "NORMAL");
    snprintf(g_latest.safety.summary, sizeof(g_latest.safety.summary), "awaiting_sensor_data");
    g_start_ns = monotonic_ns();

    pthread_mutex_lock(&g_rtt_lock);
    g_last_roundtrip_us = 0;
    pthread_mutex_unlock(&g_rtt_lock);

    g_chid = ChannelCreate(_NTO_CHF_DISCONNECT);
    if (g_chid == -1) {
        perror("ChannelCreate");
        return -1;
    }

    g_coid = ConnectAttach(ND_LOCAL_NODE, 0, g_chid, _NTO_SIDE_CHANNEL, 0);
    g_timer_coid = ConnectAttach(ND_LOCAL_NODE, 0, g_chid, _NTO_SIDE_CHANNEL, 0);
    if (g_coid == -1 || g_timer_coid == -1) {
        perror("ConnectAttach");
        cleanup_ipc_resources();
        return -1;
    }

    struct sigevent ev;
    SIGEV_PULSE_INIT(&ev, g_timer_coid, SIGEV_PULSE_PRIO_INHERIT, PULSE_CODE_HEARTBEAT, 0);
    if (timer_create(CLOCK_MONOTONIC, &ev, &g_timer_id) == -1) {
        perror("timer_create");
        cleanup_ipc_resources();
        return -1;
    }
    g_timer_ready = 1;

    struct itimerspec its;
    its.it_value.tv_sec = 1;
    its.it_value.tv_nsec = 0;
    its.it_interval.tv_sec = 1;
    its.it_interval.tv_nsec = 0;
    if (timer_settime(g_timer_id, 0, &its, NULL) == -1) {
        perror("timer_settime");
        cleanup_ipc_resources();
        return -1;
    }

    g_running = 1;
    if (pthread_create(&g_ipc_thread, NULL, ipc_server_loop, NULL) != 0) {
        perror("pthread_create");
        g_running = 0;
        cleanup_ipc_resources();
        return -1;
    }
    return 0;
}

void qnx_ipc_stop(void) {
    if (!g_running) {
        cleanup_ipc_resources();
        return;
    }
    g_running = 0;
    if (g_timer_ready) {
        timer_delete(g_timer_id);
        g_timer_ready = 0;
    }
    if (g_timer_coid != -1) {
        MsgSendPulse(g_timer_coid, -1, PULSE_CODE_SHUTDOWN, 0);
    }
    pthread_join(g_ipc_thread, NULL);
    cleanup_ipc_resources();
}

int qnx_ipc_submit_sample(const SensorSample *sample, SentinelSnapshot *out_snapshot) {
    if (!sample || g_coid == -1) return -1;

    SentinelIpcRequest req;
    SentinelIpcReply   rep;
    memset(&req, 0, sizeof(req));
    req.type = MSG_TYPE_INGEST_SAMPLE;
    req.sample = *sample;

    uint64_t t_start = monotonic_ns();
    int rc = MsgSend(g_coid, &req, sizeof(req), &rep, sizeof(rep));
    uint64_t t_end = monotonic_ns();
    if (rc == -1) {
        return -1;
    }

    uint64_t rtt_us = (t_end >= t_start) ? ((t_end - t_start) / 1000ULL) : 0ULL;
    pthread_mutex_lock(&g_rtt_lock);
    g_last_roundtrip_us = rtt_us;
    pthread_mutex_unlock(&g_rtt_lock);

    if (out_snapshot) {
        *out_snapshot = rep.snapshot;
        out_snapshot->stats.ipc_roundtrip_us = rtt_us;
        out_snapshot->stats.last_processing_us = rtt_us;
    }
    return rep.status;
}

int qnx_ipc_get_latest(SentinelSnapshot *out_snapshot) {
    if (g_coid == -1) return -1;

    SentinelIpcRequest req;
    SentinelIpcReply   rep;
    memset(&req, 0, sizeof(req));
    req.type = MSG_TYPE_GET_SNAPSHOT;

    if (MsgSend(g_coid, &req, sizeof(req), &rep, sizeof(rep)) == -1) {
        return -1;
    }
    if (out_snapshot) {
        uint64_t rtt_us = 0;
        pthread_mutex_lock(&g_rtt_lock);
        rtt_us = g_last_roundtrip_us;
        pthread_mutex_unlock(&g_rtt_lock);

        *out_snapshot = rep.snapshot;
        out_snapshot->stats.ipc_roundtrip_us = rtt_us;
        out_snapshot->stats.last_processing_us = rtt_us;
    }
    return rep.status;
}
