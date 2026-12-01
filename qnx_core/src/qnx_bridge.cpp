#include "sentinel_ipc.h"

#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <sys/utsname.h>
#include <thread>
#include <unistd.h>
#include <vector>

static constexpr size_t MAX_INGEST_LINE_BYTES   = 4096;
static constexpr size_t MAX_INGEST_BUFFER_BYTES = 8192;
static constexpr size_t MAX_INGEST_CLIENTS      = 16;
static constexpr size_t MAX_TELEMETRY_CLIENTS   = 32;
static constexpr double MAX_SAFE_U64_DOUBLE     = 9007199254740991.0;

enum class IngestMode {
    Simulated,
    Hardware
};

struct IngestWorker {
    std::thread th;
    int fd;
    std::shared_ptr<std::atomic<bool>> done;
};

static std::atomic<bool>         g_keep_running{true};
static std::atomic<uint64_t>     g_malformed_frames{0};
static std::atomic<uint64_t>     g_oversized_frames{0};
static std::mutex                g_clients_mutex;
static std::vector<int>          g_telemetry_clients;
static std::mutex                g_workers_mutex;
static std::vector<IngestWorker> g_ingest_workers;

static IngestMode  g_ingest_mode  = IngestMode::Simulated;
static std::string g_bind_ip      = "0.0.0.0";
static std::string g_qnx_sysname  = "QNX";
static std::string g_qnx_release  = "8.0.0";
static std::string g_qnx_machine  = "x86_64";
static std::string g_hostname     = "qnx-sentinel";

static void handle_signal(int) {
    g_keep_running.store(false);
}

static uint64_t epoch_ms() {
    struct timespec ts {};
    clock_gettime(CLOCK_REALTIME, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000ULL +
           static_cast<uint64_t>(ts.tv_nsec / 1000000ULL);
}

static double get_data_disk_free_mb() {
    struct statvfs st {};
    if (statvfs("/data", &st) == 0) {
        double bytes = static_cast<double>(st.f_bavail) * static_cast<double>(st.f_frsize);
        double mb = bytes / (1024.0 * 1024.0);
        return std::isfinite(mb) ? mb : -1.0;
    }
    return -1.0;
}

static void set_socket_timeouts(int fd, int recv_ms, int send_ms) {
    if (recv_ms > 0) {
        struct timeval tv {};
        tv.tv_sec = recv_ms / 1000;
        tv.tv_usec = (recv_ms % 1000) * 1000;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    }
    if (send_ms > 0) {
        struct timeval tv {};
        tv.tv_sec = send_ms / 1000;
        tv.tv_usec = (send_ms % 1000) * 1000;
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }
}

static bool send_all_fd(int fd, const std::string& data) {
    size_t offset = 0;
#ifdef MSG_NOSIGNAL
    const int flags = MSG_NOSIGNAL;
#else
    const int flags = 0;
#endif
    while (offset < data.size()) {
        ssize_t sent = send(fd, data.data() + offset, data.size() - offset, flags);
        if (sent <= 0) {
            return false;
        }
        offset += static_cast<size_t>(sent);
    }
    return true;
}

static std::string json_escape(const char* raw, size_t max_len = 256) {
    if (!raw) return "";
    std::string out;
    out.reserve(32);
    for (size_t i = 0; i < max_len && raw[i] != '\0'; ++i) {
        unsigned char c = static_cast<unsigned char>(raw[i]);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

static double safe_json_double(double v) {
    return std::isfinite(v) ? v : 0.0;
}

enum class JsonValKind {
    Number,
    String,
    Bool,
    Null,
    Other
};

static void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
        ++pos;
    }
}

static bool parse_json_string(const std::string& s, size_t& pos, std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[pos++]);
        if (c == '"') {
            return true;
        }
        if (c < 0x20) {
            return false;
        }
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char esc = s[pos++];
            switch (esc) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (pos + 4 > s.size()) return false;
                    unsigned int code = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[pos++];
                        code <<= 4;
                        if (h >= '0' && h <= '9') code |= static_cast<unsigned int>(h - '0');
                        else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned int>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned int>(h - 'A' + 10);
                        else return false;
                    }
                    out.push_back((code >= 0x20 && code <= 0x7E) ? static_cast<char>(code) : '?');
                    break;
                }
                default:
                    return false;
            }
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return false;
}

static bool parse_json_number_token(const std::string& s, size_t& pos, double& out_num, bool& out_finite) {
    size_t start = pos;
    if (pos < s.size() && s[pos] == '-') ++pos;
    if (pos >= s.size()) return false;

    if (s[pos] == '0') {
        ++pos;
        if (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
    } else if (s[pos] >= '1' && s[pos] <= '9') {
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
    } else {
        return false;
    }

    if (pos < s.size() && s[pos] == '.') {
        ++pos;
        if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
        ++pos;
        if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
        if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    std::string tok = s.substr(start, pos - start);
    errno = 0;
    char* endptr = nullptr;
    double v = std::strtod(tok.c_str(), &endptr);
    if (endptr != tok.c_str() + tok.size()) return false;
    if (errno == ERANGE || !std::isfinite(v)) {
        out_num = 0.0;
        out_finite = false;
    } else {
        out_num = v;
        out_finite = true;
    }
    return true;
}

static bool parse_json_value(
    const std::string& s,
    size_t& pos,
    int depth,
    JsonValKind& kind,
    double& num_val,
    bool& num_finite,
    bool& bool_val,
    std::string& str_val
) {
    if (depth > 16) return false;
    skip_ws(s, pos);
    if (pos >= s.size()) return false;

    char c = s[pos];
    if (c == '"') {
        kind = JsonValKind::String;
        return parse_json_string(s, pos, str_val);
    }
    if (c == 't' && s.compare(pos, 4, "true") == 0) {
        pos += 4;
        kind = JsonValKind::Bool;
        bool_val = true;
        return true;
    }
    if (c == 'f' && s.compare(pos, 5, "false") == 0) {
        pos += 5;
        kind = JsonValKind::Bool;
        bool_val = false;
        return true;
    }
    if (c == 'n' && s.compare(pos, 4, "null") == 0) {
        pos += 4;
        kind = JsonValKind::Null;
        return true;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
        kind = JsonValKind::Number;
        return parse_json_number_token(s, pos, num_val, num_finite);
    }
    if (c == '{') {
        kind = JsonValKind::Other;
        ++pos;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
        while (true) {
            skip_ws(s, pos);
            std::string dummy_key;
            if (!parse_json_string(s, pos, dummy_key)) return false;
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos] != ':') return false;
            ++pos;
            JsonValKind k2; double d2 = 0; bool f2 = false; bool b2 = false; std::string s2;
            if (!parse_json_value(s, pos, depth + 1, k2, d2, f2, b2, s2)) return false;
            skip_ws(s, pos);
            if (pos >= s.size()) return false;
            if (s[pos] == '}') { ++pos; return true; }
            if (s[pos] != ',') return false;
            ++pos;
        }
    }
    if (c == '[') {
        kind = JsonValKind::Other;
        ++pos;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
        while (true) {
            JsonValKind k2; double d2 = 0; bool f2 = false; bool b2 = false; std::string s2;
            if (!parse_json_value(s, pos, depth + 1, k2, d2, f2, b2, s2)) return false;
            skip_ws(s, pos);
            if (pos >= s.size()) return false;
            if (s[pos] == ']') { ++pos; return true; }
            if (s[pos] != ',') return false;
            ++pos;
        }
    }
    return false;
}

static bool parse_ingest_json_object(
    const std::string& line,
    SensorSample& out_sample,
    std::atomic<uint64_t>& seq_counter
) {
    std::memset(&out_sample, 0, sizeof(out_sample));
    std::snprintf(out_sample.source_tag, sizeof(out_sample.source_tag), "ingest_v1");

    size_t pos = 0;
    skip_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos;
    skip_ws(line, pos);

    bool has_seq = false;
    bool has_ts = false;
    bool has_is_sim = false;
    bool client_is_sim = (g_ingest_mode == IngestMode::Simulated);
    bool is_sim_bad_type = false;

    bool seen[6] = {false, false, false, false, false, false};
    bool ok[6]   = {false, false, false, false, false, false};
    double vals[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (pos < line.size() && line[pos] == '}') {
        ++pos;
    } else {
        while (true) {
            skip_ws(line, pos);
            std::string key;
            if (!parse_json_string(line, pos, key)) return false;
            skip_ws(line, pos);
            if (pos >= line.size() || line[pos] != ':') return false;
            ++pos;

            JsonValKind kind = JsonValKind::Other;
            double num_val = 0.0;
            bool num_finite = false;
            bool bool_val = false;
            std::string str_val;
            if (!parse_json_value(line, pos, 1, kind, num_val, num_finite, bool_val, str_val)) {
                return false;
            }

            int idx = -1;
            if (key == "engine_temp_c") idx = 0;
            else if (key == "battery_voltage_v") idx = 1;
            else if (key == "vehicle_speed_kmh") idx = 2;
            else if (key == "oil_pressure_kpa") idx = 3;
            else if (key == "rpm") idx = 4;
            else if (key == "brake_temp_c") idx = 5;

            if (idx >= 0) {
                seen[idx] = true;
                if (kind == JsonValKind::Number && num_finite) {
                    ok[idx] = true;
                    vals[idx] = num_val;
                } else {
                    ok[idx] = false;
                    vals[idx] = 0.0;
                }
            } else if (key == "sequence_id") {
                if (kind == JsonValKind::Number && num_finite && num_val >= 1.0 && num_val <= MAX_SAFE_U64_DOUBLE) {
                    out_sample.sequence_id = static_cast<uint64_t>(num_val);
                    has_seq = true;
                }
            } else if (key == "timestamp_ms") {
                if (kind == JsonValKind::Number && num_finite && num_val >= 1.0 && num_val <= MAX_SAFE_U64_DOUBLE) {
                    out_sample.timestamp_ms = static_cast<uint64_t>(num_val);
                    has_ts = true;
                }
            } else if (key == "is_simulated") {
                has_is_sim = true;
                if (kind == JsonValKind::Bool) {
                    client_is_sim = bool_val;
                } else {
                    is_sim_bad_type = true;
                }
            } else if (key == "source_tag") {
                if (kind == JsonValKind::String && !str_val.empty()) {
                    std::snprintf(out_sample.source_tag, sizeof(out_sample.source_tag), "%s", str_val.c_str());
                }
            }

            skip_ws(line, pos);
            if (pos >= line.size()) return false;
            if (line[pos] == '}') {
                ++pos;
                break;
            }
            if (line[pos] != ',') return false;
            ++pos;
        }
    }

    skip_ws(line, pos);
    if (pos != line.size()) return false;

    if (!has_seq) out_sample.sequence_id = ++seq_counter;
    if (!has_ts)  out_sample.timestamp_ms = epoch_ms();

    uint32_t fault_flags = FAULT_NONE;
    bool all_ok = true;
    for (int i = 0; i < 6; ++i) {
        if (!seen[i]) {
            fault_flags |= FAULT_MISSING_FIELD;
            all_ok = false;
        } else if (!ok[i]) {
            fault_flags |= FAULT_NON_FINITE;
            all_ok = false;
        }
    }

    out_sample.engine_temp_c = vals[0];
    out_sample.battery_voltage_v = vals[1];
    out_sample.vehicle_speed_kmh = vals[2];
    out_sample.oil_pressure_kpa = vals[3];
    out_sample.rpm = vals[4];
    out_sample.brake_temp_c = vals[5];
    out_sample.all_sensors_present = all_ok ? 1 : 0;
    out_sample.ingest_fault_flags = fault_flags;

    const bool expected_sim = (g_ingest_mode == IngestMode::Simulated);
    out_sample.is_simulated = expected_sim ? 1 : 0;
    if (is_sim_bad_type) {
        out_sample.security_flags |= SEC_PROVENANCE_INVALID_TYPE;
    } else if (has_is_sim && client_is_sim != expected_sim) {
        out_sample.security_flags |= SEC_PROVENANCE_MISMATCH;
    }
    return true;
}

static std::string snapshot_to_json(const SentinelSnapshot& snap) {
    const uint64_t malformed_cnt = g_malformed_frames.load(std::memory_order_relaxed);
    const uint64_t oversized_cnt = g_oversized_frames.load(std::memory_order_relaxed);
    const char* prov_mode = (g_ingest_mode == IngestMode::Simulated) ? "simulated" : "hardware";
    const bool effective_sim = (snap.stats.ipc_messages_processed == 0)
        ? (g_ingest_mode == IngestMode::Simulated)
        : (snap.sample.is_simulated != 0);
    const bool prov_mismatch = (snap.safety.security_flags != SEC_NONE);

    std::ostringstream oss;
    oss << std::setprecision(15)
        << "{"
        << "\"source\":\"qnx_native_core\","
        << "\"qnx_os\":\"" << json_escape(g_qnx_sysname.c_str()) << "\","
        << "\"qnx_release\":\"" << json_escape(g_qnx_release.c_str()) << "\","
        << "\"qnx_arch\":\"" << json_escape(g_qnx_machine.c_str()) << "\","
        << "\"hostname\":\"" << json_escape(g_hostname.c_str()) << "\","
        << "\"sequence_id\":" << snap.sample.sequence_id << ","
        << "\"timestamp_ms\":" << snap.sample.timestamp_ms << ","
        << "\"is_simulated\":" << (effective_sim ? "true" : "false") << ","
        << "\"provenance_mode\":\"" << prov_mode << "\","
        << "\"provenance_mismatch\":" << (prov_mismatch ? "true" : "false") << ","
        << "\"security_flags\":" << snap.safety.security_flags << ","
        << "\"source_tag\":\"" << json_escape(snap.sample.source_tag, sizeof(snap.sample.source_tag)) << "\","
        << "\"engine_temp_c\":" << safe_json_double(snap.sample.engine_temp_c) << ","
        << "\"battery_voltage_v\":" << safe_json_double(snap.sample.battery_voltage_v) << ","
        << "\"vehicle_speed_kmh\":" << safe_json_double(snap.sample.vehicle_speed_kmh) << ","
        << "\"oil_pressure_kpa\":" << safe_json_double(snap.sample.oil_pressure_kpa) << ","
        << "\"rpm\":" << safe_json_double(snap.sample.rpm) << ","
        << "\"brake_temp_c\":" << safe_json_double(snap.sample.brake_temp_c) << ","
        << "\"rule_safety_level\":\"" << json_escape(snap.safety.level_label, sizeof(snap.safety.level_label)) << "\","
        << "\"rule_reason_mask\":" << snap.safety.reason_mask << ","
        << "\"rule_fault_mask\":" << snap.safety.fault_mask << ","
        << "\"rule_summary\":\"" << json_escape(snap.safety.summary, sizeof(snap.safety.summary)) << "\","
        << "\"ipc_messages_processed\":" << snap.stats.ipc_messages_processed << ","
        << "\"heartbeat_pulses\":" << snap.stats.heartbeat_pulses << ","
        << "\"ipc_latency_us\":" << snap.stats.ipc_roundtrip_us << ","
        << "\"ipc_roundtrip_us\":" << snap.stats.ipc_roundtrip_us << ","
        << "\"safety_eval_us\":" << snap.stats.safety_eval_us << ","
        << "\"warning_count\":" << snap.stats.warning_count << ","
        << "\"critical_count\":" << snap.stats.critical_count << ","
        << "\"sensor_fault_count\":" << snap.stats.sensor_fault_count << ","
        << "\"provenance_mismatch_count\":" << snap.stats.provenance_mismatch_count << ","
        << "\"malformed_frame_count\":" << malformed_cnt << ","
        << "\"oversized_frame_count\":" << oversized_cnt << ","
        << "\"uptime_sec\":" << snap.stats.uptime_sec << ","
        << "\"data_free_mb\":" << safe_json_double(get_data_disk_free_mb())
        << "}\n";
    return oss.str();
}

static void broadcast_telemetry(const std::string& line) {
    std::vector<int> targets;
    {
        std::lock_guard<std::mutex> lock(g_clients_mutex);
        if (g_telemetry_clients.empty()) return;
        targets = g_telemetry_clients;
    }

    std::vector<int> failed;
    for (int fd : targets) {
        if (!send_all_fd(fd, line)) {
            failed.push_back(fd);
        }
    }

    if (!failed.empty()) {
        std::lock_guard<std::mutex> lock(g_clients_mutex);
        for (int bad_fd : failed) {
            for (auto it = g_telemetry_clients.begin(); it != g_telemetry_clients.end(); ++it) {
                if (*it == bad_fd) {
                    shutdown(bad_fd, SHUT_RDWR);
                    close(bad_fd);
                    g_telemetry_clients.erase(it);
                    break;
                }
            }
        }
    }
}

static int create_listen_socket(const std::string& bind_ip, uint16_t port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;

    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
        close(fd);
        errno = EINVAL;
        return -1;
    }

    if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 16) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static bool poll_accept_ready(int listen_fd, int timeout_ms) {
    struct pollfd pfd {};
    pfd.fd = listen_fd;
    pfd.events = POLLIN;
    int rc = poll(&pfd, 1, timeout_ms);
    return (rc > 0 && (pfd.revents & POLLIN) != 0);
}

static void telemetry_accept_thread(int listen_fd) {
    while (g_keep_running.load()) {
        if (!poll_accept_ready(listen_fd, 500)) {
            continue;
        }
        int client_fd = accept(listen_fd, nullptr, nullptr);
        if (client_fd < 0) {
            if (!g_keep_running.load()) break;
            continue;
        }

        set_socket_timeouts(client_fd, 0, 250);

        bool capacity_ok = false;
        {
            std::lock_guard<std::mutex> lock(g_clients_mutex);
            capacity_ok = (g_telemetry_clients.size() < MAX_TELEMETRY_CLIENTS);
        }
        if (!capacity_ok) {
            shutdown(client_fd, SHUT_RDWR);
            close(client_fd);
            continue;
        }

        SentinelSnapshot snap {};
        if (qnx_ipc_get_latest(&snap) == 0) {
            std::string line = snapshot_to_json(snap);
            if (!send_all_fd(client_fd, line)) {
                shutdown(client_fd, SHUT_RDWR);
                close(client_fd);
                continue;
            }
        }

        std::lock_guard<std::mutex> lock(g_clients_mutex);
        if (g_telemetry_clients.size() < MAX_TELEMETRY_CLIENTS) {
            g_telemetry_clients.push_back(client_fd);
        } else {
            shutdown(client_fd, SHUT_RDWR);
            close(client_fd);
        }
    }
}

static void handle_ingest_client(
    int client_fd,
    std::atomic<uint64_t>& seq_counter,
    std::shared_ptr<std::atomic<bool>> done_flag
) {
    set_socket_timeouts(client_fd, 1000, 1000);
    std::string buffer;
    buffer.reserve(1024);
    char chunk[1024];

    while (g_keep_running.load()) {
        ssize_t n = recv(client_fd, chunk, sizeof(chunk), 0);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                continue;
            }
            break;
        }
        if (n == 0) {
            break;
        }

        if (std::memchr(chunk, '\0', static_cast<size_t>(n)) != nullptr) {
            g_oversized_frames.fetch_add(1, std::memory_order_relaxed);
            send_all_fd(client_fd, "{\"status\":\"rejected\",\"error\":\"invalid_frame_nul\"}\n");
            break;
        }

        if (buffer.size() + static_cast<size_t>(n) > MAX_INGEST_BUFFER_BYTES) {
            g_oversized_frames.fetch_add(1, std::memory_order_relaxed);
            send_all_fd(client_fd, "{\"status\":\"rejected\",\"error\":\"frame_too_large\"}\n");
            break;
        }

        buffer.append(chunk, static_cast<size_t>(n));

        size_t nl = std::string::npos;
        bool fatal_frame = false;
        while ((nl = buffer.find('\n')) != std::string::npos) {
            if (nl > MAX_INGEST_LINE_BYTES) {
                g_oversized_frames.fetch_add(1, std::memory_order_relaxed);
                send_all_fd(client_fd, "{\"status\":\"rejected\",\"error\":\"line_too_large\"}\n");
                fatal_frame = true;
                break;
            }

            std::string line = buffer.substr(0, nl);
            buffer.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) continue;

            SensorSample sample {};
            if (!parse_ingest_json_object(line, sample, seq_counter)) {
                g_malformed_frames.fetch_add(1, std::memory_order_relaxed);
                send_all_fd(client_fd, "{\"status\":\"rejected\",\"error\":\"malformed_json\"}\n");
                continue;
            }

            if (sample.security_flags != SEC_NONE) {
                std::fprintf(stderr, "[QNX Sentinel Core] Provenance mismatch flagged for seq=%llu (source_tag=%s)\n",
                             static_cast<unsigned long long>(sample.sequence_id),
                             sample.source_tag);
            }

            SentinelSnapshot snap {};
            if (qnx_ipc_submit_sample(&sample, &snap) == 0) {
                std::string out_json = snapshot_to_json(snap);
                send_all_fd(client_fd, out_json);
                broadcast_telemetry(out_json);
            }
        }

        if (fatal_frame) {
            break;
        }
        if (buffer.size() > MAX_INGEST_LINE_BYTES) {
            g_oversized_frames.fetch_add(1, std::memory_order_relaxed);
            send_all_fd(client_fd, "{\"status\":\"rejected\",\"error\":\"line_too_large\"}\n");
            break;
        }
    }

    shutdown(client_fd, SHUT_RDWR);
    close(client_fd);
    done_flag->store(true);
}

static void reap_finished_workers() {
    std::lock_guard<std::mutex> lock(g_workers_mutex);
    for (auto it = g_ingest_workers.begin(); it != g_ingest_workers.end();) {
        if (it->done->load()) {
            if (it->th.joinable()) it->th.join();
            it = g_ingest_workers.erase(it);
        } else {
            ++it;
        }
    }
}

static int run_demo_cycles(int cycles) {
    const SensorSample scenarios[5] = {
        {1, epoch_ms(),  86.5, 13.9,  58.0, 320.0, 2100.0, 125.0, 1, 1, 0, FAULT_NONE, SEC_NONE, "qnx_demo_normal"},
        {2, epoch_ms(),  91.2, 13.7,  74.5, 305.0, 2550.0, 160.0, 1, 1, 0, FAULT_NONE, SEC_NONE, "qnx_demo_normal"},
        {3, epoch_ms(), 101.8, 12.0, 114.0, 175.0, 4100.0, 330.0, 1, 1, 0, FAULT_NONE, SEC_NONE, "qnx_demo_warning"},
        {4, epoch_ms(), 104.5, 11.9, 118.5, 168.0, 4350.0, 355.0, 1, 1, 0, FAULT_NONE, SEC_NONE, "qnx_demo_warning"},
        {5, epoch_ms(), 116.4, 11.1, 142.0, 118.0, 5600.0, 445.0, 1, 1, 0, FAULT_NONE, SEC_NONE, "qnx_demo_critical"}
    };

    std::printf("[QNX Sentinel Core] Running %d deterministic IPC cycles on %s %s (%s)\n",
                cycles, g_qnx_sysname.c_str(), g_qnx_release.c_str(), g_qnx_machine.c_str());

    for (int i = 0; i < cycles && g_keep_running.load(); ++i) {
        SensorSample s = scenarios[i % 5];
        s.sequence_id = static_cast<uint64_t>(i + 1);
        s.timestamp_ms = epoch_ms();
        SentinelSnapshot snap {};
        if (qnx_ipc_submit_sample(&s, &snap) == 0) {
            std::string json = snapshot_to_json(snap);
            std::printf("%s", json.c_str());
            std::fflush(stdout);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    }
    return 0;
}

static void install_signals() {
    struct sigaction sa {};
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    struct sigaction pipe_sa {};
    pipe_sa.sa_handler = SIG_IGN;
    sigemptyset(&pipe_sa.sa_mask);
    pipe_sa.sa_flags = 0;
    sigaction(SIGPIPE, &pipe_sa, nullptr);
}

int main(int argc, char* argv[]) {
    install_signals();

    bool demo_mode = false;
    int demo_cycles = 5;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--demo") == 0) {
            demo_mode = true;
            if (i + 1 < argc && std::isdigit(static_cast<unsigned char>(argv[i + 1][0]))) {
                demo_cycles = std::atoi(argv[++i]);
                if (demo_cycles <= 0) demo_cycles = 5;
            }
        } else if (std::strcmp(argv[i], "--ingest-mode") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --ingest-mode\n");
                return 2;
            }
            const char* val = argv[++i];
            if (std::strcmp(val, "simulated") == 0) {
                g_ingest_mode = IngestMode::Simulated;
            } else if (std::strcmp(val, "hardware") == 0) {
                g_ingest_mode = IngestMode::Hardware;
            } else {
                std::fprintf(stderr, "Invalid --ingest-mode '%s' (expected simulated|hardware)\n", val);
                return 2;
            }
        } else if (std::strcmp(argv[i], "--bind") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --bind\n");
                return 2;
            }
            g_bind_ip = argv[++i];
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    struct utsname u {};
    if (uname(&u) == 0) {
        g_qnx_sysname = u.sysname;
        g_qnx_release = u.release;
        g_qnx_machine = u.machine;
        g_hostname = u.nodename;
    }

    if (qnx_ipc_start() != 0) {
        std::fprintf(stderr, "[QNX Sentinel Core] Failed to initialize QNX IPC channel.\n");
        return 1;
    }

    if (demo_mode) {
        int rc = run_demo_cycles(demo_cycles);
        qnx_ipc_stop();
        return rc;
    }

    int telemetry_fd = create_listen_socket(g_bind_ip, SENTINEL_TELEMETRY_PORT);
    int ingest_fd = create_listen_socket(g_bind_ip, SENTINEL_INGEST_PORT);
    if (telemetry_fd < 0 || ingest_fd < 0) {
        std::fprintf(stderr, "[QNX Sentinel Core] Failed to bind %s ports %d / %d: %s\n",
                     g_bind_ip.c_str(), SENTINEL_TELEMETRY_PORT, SENTINEL_INGEST_PORT, std::strerror(errno));
        if (telemetry_fd >= 0) close(telemetry_fd);
        if (ingest_fd >= 0) close(ingest_fd);
        qnx_ipc_stop();
        return 1;
    }

    std::printf("[QNX Sentinel Core] Ready on %s %s (%s) | Bind %s | Mode %s | Ingest TCP :%d | Telemetry TCP :%d\n",
                g_qnx_sysname.c_str(), g_qnx_release.c_str(), g_qnx_machine.c_str(),
                g_bind_ip.c_str(),
                (g_ingest_mode == IngestMode::Simulated ? "simulated" : "hardware"),
                SENTINEL_INGEST_PORT, SENTINEL_TELEMETRY_PORT);
    std::fflush(stdout);

    std::thread tel_thread(telemetry_accept_thread, telemetry_fd);
    std::atomic<uint64_t> seq_counter{0};

    while (g_keep_running.load()) {
        reap_finished_workers();
        if (!poll_accept_ready(ingest_fd, 500)) {
            continue;
        }
        int client_fd = accept(ingest_fd, nullptr, nullptr);
        if (client_fd < 0) {
            if (!g_keep_running.load()) break;
            continue;
        }

        std::lock_guard<std::mutex> lock(g_workers_mutex);
        if (g_ingest_workers.size() >= MAX_INGEST_CLIENTS) {
            send_all_fd(client_fd, "{\"status\":\"rejected\",\"error\":\"too_many_clients\"}\n");
            shutdown(client_fd, SHUT_RDWR);
            close(client_fd);
            continue;
        }

        auto done_flag = std::make_shared<std::atomic<bool>>(false);
        std::thread th(handle_ingest_client, client_fd, std::ref(seq_counter), done_flag);
        g_ingest_workers.push_back(IngestWorker{std::move(th), client_fd, done_flag});
    }

    shutdown(ingest_fd, SHUT_RDWR);
    close(ingest_fd);
    shutdown(telemetry_fd, SHUT_RDWR);
    close(telemetry_fd);

    if (tel_thread.joinable()) tel_thread.join();

    {
        std::lock_guard<std::mutex> lock(g_clients_mutex);
        for (int fd : g_telemetry_clients) {
            shutdown(fd, SHUT_RDWR);
            close(fd);
        }
        g_telemetry_clients.clear();
    }

    std::vector<IngestWorker> remaining_workers;
    {
        std::lock_guard<std::mutex> lock(g_workers_mutex);
        for (auto& w : g_ingest_workers) {
            shutdown(w.fd, SHUT_RDWR);
        }
        remaining_workers = std::move(g_ingest_workers);
        g_ingest_workers.clear();
    }
    for (auto& w : remaining_workers) {
        if (w.th.joinable()) w.th.join();
    }

    qnx_ipc_stop();
    return 0;
}
