#include "app/h3_server_parity_api.hpp"
#include "r9700/paths.hpp"

#ifdef R9700_HAVE_FULL_PIPELINE
#include "app/h3_full_parity_runner.hpp"
#endif

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

using r9700::app::FullModeExecutionPlan;
using r9700::app::H3ServerParityApi;
using r9700::app::ParityCliRequest;
using r9700::app::ReleaseManifest;
using r9700::app::ServerHttpResponse;
using r9700::app::ServerParityApiConfig;
using r9700::app::StageGateMetrics;
using r9700::app::Tier1BridgeConfig;
using r9700::app::Tier1BridgeResult;
using r9700::app::Tier1ParityBridge;

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

const char* http_reason_phrase(int code) noexcept {
    switch (code) {
        case 200: return "OK";
        case 202: return "Accepted";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "OK";
    }
}

bool read_sysfs_u64(const fs::path& p, uint64_t& v) {
    std::ifstream ifs(p);
    std::string s;
    if (!ifs.is_open() || !(ifs >> s)) return false;
    char* endp = nullptr;
    unsigned long long x = std::strtoull(s.c_str(), &endp, 0);
    return (endp != s.c_str()) ? (v = static_cast<uint64_t>(x), true) : false;
}

struct GpuSnapshot {
    bool found = false;
    std::string card, power_profile = "unknown";
    uint64_t vram_total = 0, vram_used = 0;
    int64_t busy_pct = -1;
    double power_cap_w = 0.0, power_default_w = 0.0, temp_c = 0.0;
};

GpuSnapshot read_r9700_snapshot() {
    GpuSnapshot snap{};
    std::error_code ec;
    if (!fs::exists("/sys/class/drm", ec)) return snap;
    for (const auto& e : fs::directory_iterator("/sys/class/drm", ec)) {
        const std::string n = e.path().filename().string();
        if (n.rfind("card", 0) != 0 || n.size() <= 4 || n.find('-') != std::string::npos ||
            !std::isdigit(static_cast<unsigned char>(n[4]))) {
            continue;
        }
        const fs::path dev = e.path() / "device";
        uint64_t vend = 0, did = 0, tot = 0, used = 0, busy = 0;
        if (!read_sysfs_u64(dev / "vendor", vend) || vend != 0x1002) continue;
        (void)read_sysfs_u64(dev / "device", did);
        (void)read_sysfs_u64(dev / "mem_info_vram_total", tot);
        (void)read_sysfs_u64(dev / "mem_info_vram_used", used);
        const bool has_b = read_sysfs_u64(dev / "gpu_busy_percent", busy);
        if (snap.found && did != 0x7551 && tot <= snap.vram_total) continue;
        snap = GpuSnapshot{true, n, "unknown", tot, used, has_b ? static_cast<int64_t>(busy) : -1};
        if (fs::exists(dev / "hwmon", ec)) {
            for (const auto& hm : fs::directory_iterator(dev / "hwmon", ec)) {
                uint64_t cap = 0, dcap = 0, tmc = 0;
                if (read_sysfs_u64(hm.path() / "power1_cap", cap)) snap.power_cap_w = static_cast<double>(cap) / 1e6;
                if (read_sysfs_u64(hm.path() / "power1_cap_default", dcap)) snap.power_default_w = static_cast<double>(dcap) / 1e6;
                if (read_sysfs_u64(hm.path() / "temp1_input", tmc)) snap.temp_c = static_cast<double>(tmc) / 1e3;
                break;
            }
        }
        if (std::fabs(snap.power_cap_w - 210.0) <= 10.0) snap.power_profile = "210W_silent";
        else if (std::fabs(snap.power_cap_w - 300.0) <= 10.0) snap.power_profile = "300W_stock";
        else if (snap.power_cap_w > 0.0) snap.power_profile = "custom";
        if (did == 0x7551) break;
    }
    return snap;
}

size_t find_top_level_json_value(std::string_view js, std::string_view key) {
    int depth = 0;
    bool in_str = false;
    for (size_t i = 0; i < js.size(); ++i) {
        const char c = js[i];
        if (in_str) {
            if (c == '\\' && i + 1 < js.size()) ++i;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '{' || c == '[') {
            ++depth;
            continue;
        }
        if (c == '}' || c == ']') {
            --depth;
            continue;
        }
        if (c == '"') {
            size_t j = i + 1;
            std::string cur;
            while (j < js.size()) {
                if (js[j] == '\\' && j + 1 < js.size()) {
                    cur.push_back(js[j + 1]);
                    j += 2;
                } else if (js[j] == '"') {
                    break;
                } else {
                    cur.push_back(js[j++]);
                }
            }
            if (j >= js.size()) return std::string_view::npos;
            size_t k = j + 1;
            while (k < js.size() && std::isspace(static_cast<unsigned char>(js[k]))) ++k;
            if (depth == 1 && k < js.size() && js[k] == ':' && cur == key) {
                ++k;
                while (k < js.size() && std::isspace(static_cast<unsigned char>(js[k]))) ++k;
                return k;
            }
            i = j;
        }
    }
    return std::string_view::npos;
}

int64_t extract_json_i64(const std::string& js, const std::string& key, int64_t def_val) {
    const size_t p = find_top_level_json_value(js, key);
    if (p == std::string_view::npos || p >= js.size()) return def_val;
    char* endp = nullptr;
    errno = 0;
    long long v = std::strtoll(js.c_str() + p, &endp, 10);
    return (errno != 0 || endp == js.c_str() + p) ? def_val : static_cast<int64_t>(v);
}

std::string extract_json_str(const std::string& js, const std::string& key) {
    size_t p = find_top_level_json_value(js, key);
    if (p == std::string_view::npos || p >= js.size() || js[p] != '"') return "";
    ++p;
    std::string out;
    while (p < js.size()) {
        char c = js[p++];
        if (c == '"') return out;
        if (c == '\\' && p < js.size()) {
            char e = js[p++];
            if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else out.push_back(e);
        } else {
            out.push_back(c);
        }
    }
    return "";
}

uint64_t now_mono_us() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

std::string strip_query_and_slash(std::string_view p) {
    const size_t q = p.find('?');
    std::string s(q == std::string_view::npos ? p : p.substr(0, q));
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    return s;
}

struct QueuedParityJob {
    std::string id;
    std::string status = "queued";  // queued | running | done | succeeded | error
    std::string mode = "t2va";
    bool is_twopass = false;
    bool is_legacy_mock_delay = false;
    int mock_delay_ms = 0;
    std::string request_json;
    FullModeExecutionPlan plan{};
    std::string output_path;
    std::string manifest_path;
    std::string error_msg;
    uint64_t exec_seq = 0;
    uint64_t start_mono_us = 0;
    uint64_t end_mono_us = 0;
    double total_elapsed_ms = 0.0;
    uint64_t max_post_free_mib = 0;
    std::string parity_job_json;
    bool sync_waiter = false;
    ServerHttpResponse sync_resp{500, "application/json", "{\"ok\":false}" };
};

bool is_strictly_inside_canon_dir(const fs::path& file_path, const fs::path& base_canon) {
    if (file_path.empty() || base_canon.empty()) return false;
    std::error_code ec;
    if (fs::is_symlink(file_path, ec)) return false;
    const fs::path canon = fs::weakly_canonical(file_path, ec);
    if (ec || canon.empty()) return false;
    const fs::path rel = canon.lexically_relative(base_canon);
    if (rel.empty() || rel == ".") return false;
    for (const auto& part : rel) {
        if (part == "..") return false;
    }
    return true;
}

ServerParityApiConfig make_server_api_config(
    const std::string& models_dir,
    const fs::path& out_dir,
    const std::string& input_dir,
    const std::string& tokenizer_dir,
    bool mock_worker) {
    ServerParityApiConfig cfg{};
    cfg.models_dir = models_dir;
    cfg.out_dir = out_dir.string();
    cfg.input_dir = input_dir;
    cfg.tokenizer_dir = tokenizer_dir;
    cfg.max_retained_jobs = 1024;
    cfg.bridge_config.probe_weights_on_disk = !mock_worker;
    if (mock_worker) {
        cfg.bridge_config.synthetic.allow_synthetic_weights = true;
        cfg.bridge_config.synthetic.allow_synthetic_media = true;
        cfg.bridge_config.synthetic.default_hidden_size = 64;
        cfg.bridge_config.synthetic.default_num_layers = 2;
    }
    return cfg;
}

class H3SingleQueueServer {
public:
    static constexpr size_t kHttpWorkerCount = 8;
    static constexpr size_t kMaxPendingHttpClients = 64;
    static constexpr size_t kMaxRetainedJobs = 1024;
    static constexpr size_t kMaxHttpHeaderBytes = 64u * 1024u;
    static constexpr size_t kMaxHttpBodyBytes = 1u << 20;

    H3SingleQueueServer(
        std::string host,
        uint16_t port,
        bool mock_worker,
        fs::path out_dir,
        std::string models_dir = r9700::default_models_dir(),
        std::string input_dir = "",
        std::string tokenizer_dir = "")
        : host_(std::move(host)),
          port_(port),
          mock_worker_(mock_worker),
          out_dir_(std::move(out_dir)),
          models_dir_(std::move(models_dir)),
          input_dir_(std::move(input_dir)),
          tokenizer_dir_(std::move(tokenizer_dir)),
          parity_api_(make_server_api_config(models_dir_, out_dir_, input_dir_, tokenizer_dir_, mock_worker)) {}

    ~H3SingleQueueServer() { stop(); }

    bool start() {
        std::error_code ec;
        fs::create_directories(out_dir_, ec);
        ec.clear();
        out_dir_canon_ = fs::weakly_canonical(out_dir_, ec);
        if (ec || out_dir_canon_.empty()) return false;
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) return false;
        int opt = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{AF_INET, htons(port_), {}, {}};
        if (::inet_pton(AF_INET, host_.c_str(), &addr.sin_addr) <= 0 ||
            ::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
            ::listen(listen_fd_, 64) < 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            return false;
        }
        socklen_t alen = sizeof(addr);
        if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
            bound_port_ = ntohs(addr.sin_port);
        }
        running_.store(true);
        http_workers_.reserve(kHttpWorkerCount);
        for (size_t i = 0; i < kHttpWorkerCount; ++i) {
            http_workers_.emplace_back(&H3SingleQueueServer::http_worker_loop, this);
        }
        worker_thread_ = std::thread(&H3SingleQueueServer::worker_loop, this);
        accept_thread_ = std::thread(&H3SingleQueueServer::accept_loop, this);
        return true;
    }

    void stop() {
        if (!running_.exchange(false)) return;
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        cv_.notify_all();
        done_cv_.notify_all();
        http_cv_.notify_all();
        if (accept_thread_.joinable()) accept_thread_.join();
        {
            std::lock_guard<std::mutex> hlk(http_mu_);
            while (!client_fds_.empty()) {
                ::close(client_fds_.front());
                client_fds_.pop_front();
            }
        }
        http_cv_.notify_all();
        for (auto& th : http_workers_) {
            if (th.joinable()) th.join();
        }
        http_workers_.clear();
        if (worker_thread_.joinable()) worker_thread_.join();
    }

    uint16_t bound_port() const { return bound_port_; }

private:
    void execute_queued_job(QueuedParityJob& job) {
        if (job.sync_waiter) {
            if (mock_worker_ || job.plan.request.dry_run) {
                job.sync_resp = parity_api_.handle_post_render(job.request_json);
            } else {
#ifdef R9700_HAVE_FULL_PIPELINE
                Tier1BridgeResult bres{};
                std::string err;
                const int rc = r9700::app::execute_full_h3_parity_render(job.plan, &bres, &err);
                if (rc != 0) {
                    job.error_msg = err.empty() ? "execute_full_h3_parity_render failed" : err;
                    job.sync_resp = ServerHttpResponse{
                        500,
                        "application/json",
                        "{\"ok\":false,\"error\":{\"code\":\"render_execution_failed\",\"message\":\"" +
                            json_escape(job.error_msg) + "\"}}"};
                } else {
                    job.output_path = job.plan.request.out_path;
                    job.manifest_path = job.output_path + ".manifest.json";
                    job.total_elapsed_ms = 0.0;
                    for (const auto& sm : bres.pipeline_result.stage_metrics) {
                        job.total_elapsed_ms += sm.elapsed_ms;
                        job.max_post_free_mib = std::max(job.max_post_free_mib, sm.post_free_delta_mib);
                    }
                    std::ostringstream js;
                    js << "{\"ok\":true,\"job_id\":\"" << json_escape(job.id)
                       << "\",\"status\":\"succeeded\",\"mode\":\"" << json_escape(job.mode)
                       << "\",\"is_twopass\":" << (job.is_twopass ? "true" : "false")
                       << ",\"output_mp4_path\":\"" << json_escape(job.output_path)
                       << "\",\"manifest_path\":\"" << json_escape(job.manifest_path)
                       << "\",\"total_elapsed_ms\":" << job.total_elapsed_ms << "}";
                    job.parity_job_json = js.str();
                    job.sync_resp = ServerHttpResponse{200, "application/json", job.parity_job_json};
                }
#else
                job.error_msg = "R9700_HAVE_FULL_PIPELINE not enabled; launch with --mock-worker";
                job.sync_resp = ServerHttpResponse{
                    503,
                    "application/json",
                    "{\"ok\":false,\"error\":{\"code\":\"gpu_disabled\",\"message\":\"" +
                        json_escape(job.error_msg) + "\"}}"};
#endif
            }
            return;
        }

        if (mock_worker_) {
            if (job.mock_delay_ms > 0) {
                std::this_thread::sleep_for(
                    std::chrono::milliseconds(std::clamp(job.mock_delay_ms, 1, 2000)));
            }
            if (job.is_legacy_mock_delay) {
                std::ofstream ofs(job.output_path, std::ios::binary);
                ofs << "MOCK_MP4";
                return;
            }
            Tier1ParityBridge bridge(parity_api_.config().bridge_config);
            Tier1BridgeResult bres{};
            std::string err;
            if (!bridge.execute_plan(job.plan, bres, &err)) {
                job.error_msg = err.empty() ? "mock parity bridge execution failed" : err;
                return;
            }
            job.total_elapsed_ms = 0.0;
            for (const auto& sm : bres.pipeline_result.stage_metrics) {
                job.total_elapsed_ms += sm.elapsed_ms;
                job.max_post_free_mib = std::max(job.max_post_free_mib, sm.post_free_delta_mib);
            }
            std::ofstream ofs(job.output_path, std::ios::binary);
            ofs << "MOCK_PARITY_MP4";
            return;
        }

#ifdef R9700_HAVE_FULL_PIPELINE
        Tier1BridgeResult bres{};
        std::string err;
        const int rc = r9700::app::execute_full_h3_parity_render(job.plan, &bres, &err);
        if (rc != 0) {
            job.error_msg = err.empty() ? "execute_full_h3_parity_render failed" : err;
            return;
        }
        job.total_elapsed_ms = 0.0;
        for (const auto& sm : bres.pipeline_result.stage_metrics) {
            job.total_elapsed_ms += sm.elapsed_ms;
            job.max_post_free_mib = std::max(job.max_post_free_mib, sm.post_free_delta_mib);
        }
#else
        job.error_msg = "R9700_HAVE_FULL_PIPELINE not enabled; launch with --mock-worker";
#endif
    }

    void worker_loop() {
        while (true) {
            std::shared_ptr<QueuedParityJob> job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return !running_.load() || !fifo_.empty(); });
                if (fifo_.empty() && !running_.load()) break;
                const std::string jid = fifo_.front();
                fifo_.pop_front();
                running_job_id_ = jid;
                job = jobs_[jid];
                job->status = "running";
                job->exec_seq = ++exec_counter_;
                job->start_mono_us = now_mono_us();
            }

            QueuedParityJob local_copy = *job;
            execute_queued_job(local_copy);

            {
                std::lock_guard<std::mutex> lk(mu_);
                job->end_mono_us = now_mono_us();
                job->sync_resp = std::move(local_copy.sync_resp);
                job->parity_job_json = std::move(local_copy.parity_job_json);
                job->total_elapsed_ms = local_copy.total_elapsed_ms;
                job->max_post_free_mib = local_copy.max_post_free_mib;
                const bool ok = job->sync_waiter ? (job->sync_resp.status_code == 200) : local_copy.error_msg.empty();
                if (ok) {
                    job->status = "done";
                    if (!local_copy.output_path.empty()) job->output_path = local_copy.output_path;
                    job->manifest_path = job->output_path + ".manifest.json";
                    ++completed_count_;
                } else {
                    job->status = "error";
                    job->error_msg = local_copy.error_msg;
                    ++error_count_;
                }
                running_job_id_.clear();
                completed_job_order_.push_back(job->id);
                while (completed_job_order_.size() > kMaxRetainedJobs) {
                    const std::string evict_id = completed_job_order_.front();
                    completed_job_order_.pop_front();
                    jobs_.erase(evict_id);
                }
            }
            done_cv_.notify_all();
        }
    }

    void http_worker_loop() {
        while (true) {
            int cfd = -1;
            {
                std::unique_lock<std::mutex> hlk(http_mu_);
                http_cv_.wait(hlk, [&] { return !running_.load() || !client_fds_.empty(); });
                if (client_fds_.empty() && !running_.load()) break;
                if (client_fds_.empty()) continue;
                cfd = client_fds_.front();
                client_fds_.pop_front();
            }
            handle_client(cfd);
            ::close(cfd);
        }
    }

    void accept_loop() {
        while (running_.load()) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (cfd < 0) continue;
            bool accepted = false;
            {
                std::lock_guard<std::mutex> hlk(http_mu_);
                if (running_.load() && client_fds_.size() < kMaxPendingHttpClients) {
                    client_fds_.push_back(cfd);
                    accepted = true;
                }
            }
            if (accepted) {
                http_cv_.notify_one();
            } else {
                send_http(cfd, 503, "{\"ok\":false,\"error\":\"server_busy\"}");
                ::close(cfd);
            }
        }
    }

    static void send_http(int fd, int code, const std::string& body, const std::string& ctype = "application/json") {
        std::string resp = "HTTP/1.1 " + std::to_string(code) + " " + http_reason_phrase(code) +
                           "\r\nContent-Type: " + ctype + "\r\nContent-Length: " +
                           std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        for (size_t sent = 0; sent < resp.size();) {
            ssize_t n = ::send(fd, resp.data() + sent, resp.size() - sent, MSG_NOSIGNAL);
            if (n <= 0) break;
            sent += static_cast<size_t>(n);
        }
    }

    bool prepare_job_plan(
        const std::string& body,
        const std::string& default_out_path,
        QueuedParityJob& job,
        std::string* err) {
        const int64_t delay_ms = extract_json_i64(body, "mock_delay_ms", 0);
        if (mock_worker_ && delay_ms > 0 && find_top_level_json_value(body, "mode") == std::string_view::npos &&
            find_top_level_json_value(body, "frames") == std::string_view::npos) {
            if (!is_strictly_inside_canon_dir(fs::path(default_out_path), out_dir_canon_)) {
                if (err) *err = "default_out_path outside server output directory";
                return false;
            }
            job.is_legacy_mock_delay = true;
            job.mock_delay_ms = static_cast<int>(delay_ms);
            job.output_path = default_out_path;
            job.manifest_path = default_out_path + ".manifest.json";
            return true;
        }
        job.mock_delay_ms = static_cast<int>(std::max<int64_t>(0, delay_ms));
        if (!parity_api_.prepare_http_plan(body, job.id, job.plan, err)) return false;
        if (!is_strictly_inside_canon_dir(fs::path(job.plan.request.out_path), out_dir_canon_)) {
            if (err) *err = "out_path rejected: must reside strictly inside server output directory";
            return false;
        }
        job.mode = r9700::models::h3::to_string(job.plan.validated.mode);
        job.is_twopass = job.plan.is_twopass;
        job.output_path = job.plan.request.out_path;
        job.manifest_path = job.output_path + ".manifest.json";
        return true;
    }

    std::string format_job_status_json(const QueuedParityJob& j) const {
        std::ostringstream js;
        js << "{\"ok\":true,\"job_id\":\"" << json_escape(j.id)
           << "\",\"status\":\"" << json_escape(j.status)
           << "\",\"mode\":\"" << json_escape(j.mode)
           << "\",\"is_twopass\":" << (j.is_twopass ? "true" : "false")
           << ",\"exec_seq\":" << j.exec_seq
           << ",\"start_us\":" << j.start_mono_us
           << ",\"end_us\":" << j.end_mono_us
           << ",\"total_elapsed_ms\":" << j.total_elapsed_ms
           << ",\"max_vmm_post_free_mib\":" << j.max_post_free_mib
           << ",\"output_path\":\"" << json_escape(j.output_path)
           << "\",\"manifest_path\":\"" << json_escape(j.manifest_path)
           << "\",\"error\":\"" << json_escape(j.error_msg) << "\"}";
        return js.str();
    }

    struct JobArtifactSnapshot {
        std::string id;
        std::string status;
        std::string mode;
        bool is_twopass = false;
        std::string output_path;
        std::string manifest_path;
    };

    static JobArtifactSnapshot make_artifact_snapshot(const QueuedParityJob& j) {
        return JobArtifactSnapshot{j.id, j.status, j.mode, j.is_twopass, j.output_path, j.manifest_path};
    }

    std::string format_artifact_json(const JobArtifactSnapshot& j) const {
        std::error_code ec;
        const bool out_confined = !j.output_path.empty() &&
                                  is_strictly_inside_canon_dir(fs::path(j.output_path), out_dir_canon_);
        const bool out_exists = out_confined && fs::is_regular_file(j.output_path, ec) && !ec;
        const uint64_t out_bytes = out_exists ? static_cast<uint64_t>(fs::file_size(j.output_path, ec)) : 0ULL;
        const bool mf_confined = !j.manifest_path.empty() &&
                                 is_strictly_inside_canon_dir(fs::path(j.manifest_path), out_dir_canon_);
        const bool mf_exists = mf_confined && fs::is_regular_file(j.manifest_path, ec) && !ec;
        const std::string safe_out = out_confined ? j.output_path : "";
        const std::string safe_mf = mf_confined ? j.manifest_path : "";
        std::ostringstream js;
        js << "{\"ok\":true,\"job_id\":\"" << json_escape(j.id)
           << "\",\"status\":\"" << json_escape(j.status)
           << "\",\"mode\":\"" << json_escape(j.mode)
           << "\",\"is_twopass\":" << (j.is_twopass ? "true" : "false")
           << ",\"artifacts\":{\"output_mp4_path\":\"" << json_escape(safe_out)
           << "\",\"output_exists\":" << (out_exists ? "true" : "false")
           << ",\"output_size_bytes\":" << out_bytes
           << ",\"manifest_path\":\"" << json_escape(safe_mf)
           << "\",\"manifest_exists\":" << (mf_exists ? "true" : "false")
           << "}}";
        return js.str();
    }

    static bool parse_content_length_header(
        std::string_view headers,
        size_t& out_len,
        bool& out_too_large) {
        out_len = 0;
        out_too_large = false;
        bool seen = false;
        size_t pos = headers.find("\r\n");
        while (pos != std::string_view::npos) {
            pos += 2;
            const size_t next = headers.find("\r\n", pos);
            const std::string_view line = (next == std::string_view::npos)
                ? headers.substr(pos)
                : headers.substr(pos, next - pos);
            constexpr std::string_view kPrefix = "content-length:";
            if (line.size() >= kPrefix.size()) {
                bool match = true;
                for (size_t i = 0; i < kPrefix.size(); ++i) {
                    if (std::tolower(static_cast<unsigned char>(line[i])) != kPrefix[i]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    std::string val_str(line.substr(kPrefix.size()));
                    size_t b = 0, e = val_str.size();
                    while (b < e && std::isspace(static_cast<unsigned char>(val_str[b]))) ++b;
                    while (e > b && std::isspace(static_cast<unsigned char>(val_str[e - 1]))) --e;
                    val_str = val_str.substr(b, e - b);
                    if (val_str.empty() || val_str[0] == '-' || val_str[0] == '+') return false;
                    char* endp = nullptr;
                    errno = 0;
                    unsigned long long v = std::strtoull(val_str.c_str(), &endp, 10);
                    if (endp == val_str.c_str() || *endp != '\0') return false;
                    if (errno == ERANGE || v > kMaxHttpBodyBytes) {
                        out_too_large = true;
                        return false;
                    }
                    if (seen && out_len != static_cast<size_t>(v)) return false;
                    out_len = static_cast<size_t>(v);
                    seen = true;
                }
            }
            pos = next;
        }
        return true;
    }

    void handle_client(int fd) {
        timeval tv{5, 0};
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        std::string raw;
        char buf[4096];
        size_t header_end = std::string::npos, content_len = 0;
        const size_t max_wire = kMaxHttpHeaderBytes + 4 + kMaxHttpBodyBytes;
        while (raw.size() <= max_wire) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<size_t>(n));
            if (header_end == std::string::npos) {
                header_end = raw.find("\r\n\r\n");
                if (header_end == std::string::npos) {
                    if (raw.size() > kMaxHttpHeaderBytes) {
                        send_http(fd, 413, "{\"ok\":false,\"error\":\"headers_too_large\"}");
                        return;
                    }
                    continue;
                }
                if (header_end > kMaxHttpHeaderBytes) {
                    send_http(fd, 413, "{\"ok\":false,\"error\":\"headers_too_large\"}");
                    return;
                }
                bool too_large = false;
                if (!parse_content_length_header(std::string_view(raw).substr(0, header_end), content_len, too_large)) {
                    if (too_large) {
                        send_http(fd, 413, "{\"ok\":false,\"error\":\"payload_too_large\"}");
                    } else {
                        send_http(fd, 400, "{\"ok\":false,\"error\":\"invalid_content_length\"}");
                    }
                    return;
                }
            }
            if (header_end != std::string::npos && raw.size() - (header_end + 4) >= content_len) break;
        }
        if (header_end == std::string::npos) {
            send_http(fd, 400, "{\"ok\":false,\"error\":\"bad_http\"}");
            return;
        }
        if (raw.size() - (header_end + 4) < content_len) {
            send_http(fd, 400, "{\"ok\":false,\"error\":\"truncated_http_body\"}");
            return;
        }
        std::string method, raw_path;
        std::istringstream(raw.substr(0, header_end)) >> method >> raw_path;
        if (method.empty() || raw_path.empty()) {
            send_http(fd, 400, "{\"ok\":false,\"error\":\"bad_request_line\"}");
            return;
        }
        const std::string clean = strip_query_and_slash(raw_path);
        const std::string body = raw.substr(header_end + 4, content_len);

        if (method == "GET" && clean == "/health") {
            send_http(fd, 200,
                      std::string("{\"status\":\"ok\",\"mode\":\"") +
                          (mock_worker_ ? "mock_worker" : "full_pipeline") +
                          "\",\"single_gpu_queue\":true}");
            return;
        }

        // Capabilities & Plan via H3ServerParityApi
        if (method == "GET" && (clean == "/v1/h3/capabilities" || clean == "/v1/capabilities")) {
            const auto r = parity_api_.handle_get_capabilities();
            send_http(fd, r.status_code, r.body, r.content_type);
            return;
        }
        if (method == "POST" && (clean == "/v1/h3/plan" || clean == "/v1/plan")) {
            const auto r = parity_api_.handle_post_plan(body);
            send_http(fd, r.status_code, r.body, r.content_type);
            return;
        }

        // Queue & GPU status
        if (method == "GET" && (clean == "/v1/status" || clean == "/v1/h3/status")) {
            size_t qlen = 0, done_n = 0, err_n = 0;
            std::string run_id;
            {
                std::lock_guard<std::mutex> lk(mu_);
                qlen = fifo_.size();
                run_id = running_job_id_;
                done_n = completed_count_;
                err_n = error_count_;
            }
            const GpuSnapshot g = read_r9700_snapshot();
            std::ostringstream js;
            js << std::fixed << std::setprecision(1)
               << "{\"status\":\"ok\",\"single_gpu_queue\":true,\"queue_length\":" << qlen
               << ",\"running_job_id\":" << (run_id.empty() ? "null" : ("\"" + json_escape(run_id) + "\""))
               << ",\"completed_jobs\":" << done_n << ",\"error_jobs\":" << err_n
               << ",\"gpu\":{\"found\":" << (g.found ? "true" : "false")
               << ",\"card\":\"" << json_escape(g.card)
               << "\",\"vram_used_bytes\":" << g.vram_used
               << ",\"vram_total_bytes\":" << g.vram_total
               << ",\"gpu_busy_percent\":" << g.busy_pct
               << ",\"power_cap_w\":" << g.power_cap_w
               << ",\"power_profile\":\"" << json_escape(g.power_profile)
               << "\",\"temp_c\":" << g.temp_c << "}}";
            send_http(fd, 200, js.str());
            return;
        }

        // Async FIFO single-queue submit
        if (method == "POST" && (clean == "/v1/h3/submit" || clean == "/v1/submit" || clean == "/v1/render")) {
            auto job = std::make_shared<QueuedParityJob>();
            size_t qpos = 0;
            std::string err;
            {
                std::lock_guard<std::mutex> lk(mu_);
                char b[32];
                std::snprintf(b, sizeof(b), "job_%06llu", static_cast<unsigned long long>(++submit_counter_));
                job->id = b;
            }
            job->request_json = body;
            const std::string def_out = (out_dir_ / (job->id + ".mp4")).string();
            if (!prepare_job_plan(body, def_out, *job, &err)) {
                send_http(fd, 400,
                          "{\"ok\":false,\"error\":{\"code\":\"invalid_request\",\"message\":\"" +
                              json_escape(err) + "\"}}");
                return;
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                jobs_[job->id] = job;
                fifo_.push_back(job->id);
                qpos = fifo_.size();
            }
            cv_.notify_one();
            send_http(fd, 200,
                      "{\"ok\":true,\"job_id\":\"" + job->id +
                          "\",\"status\":\"queued\",\"mode\":\"" + json_escape(job->mode) +
                          "\",\"is_twopass\":" + (job->is_twopass ? "true" : "false") +
                          ",\"queue_position\":" + std::to_string(qpos) + "}");
            return;
        }

        // Synchronous parity render serialized through the exact same single GPU FIFO worker
        if (method == "POST" && clean == "/v1/h3/render") {
            auto job = std::make_shared<QueuedParityJob>();
            job->sync_waiter = true;
            job->request_json = body;
            {
                std::lock_guard<std::mutex> lk(mu_);
                char b[32];
                std::snprintf(b, sizeof(b), "job_%06llu", static_cast<unsigned long long>(++submit_counter_));
                job->id = b;
            }
            std::string err;
            const std::string def_out = (out_dir_ / (job->id + ".mp4")).string();
            if (!prepare_job_plan(body, def_out, *job, &err)) {
                const auto r = parity_api_.handle_post_render(body);
                send_http(fd, r.status_code, r.body, r.content_type);
                return;
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                jobs_[job->id] = job;
                fifo_.push_back(job->id);
            }
            cv_.notify_one();
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [&] { return !running_.load() || job->status == "done" || job->status == "error"; });
            send_http(fd, job->sync_resp.status_code, job->sync_resp.body, job->sync_resp.content_type);
            return;
        }

        // Artifacts list & per-job artifact lookup (snapshot under mu_, stat outside mu_)
        if (method == "GET" && (clean == "/v1/h3/artifacts" || clean == "/v1/artifacts")) {
            std::vector<JobArtifactSnapshot> snaps;
            {
                std::lock_guard<std::mutex> lk(mu_);
                snaps.reserve(jobs_.size());
                for (const auto& [jid, jptr] : jobs_) {
                    if (jptr) snaps.push_back(make_artifact_snapshot(*jptr));
                }
            }
            std::ostringstream js;
            js << "{\"ok\":true,\"artifacts\":[";
            for (size_t i = 0; i < snaps.size(); ++i) {
                if (i) js << ",";
                js << format_artifact_json(snaps[i]);
            }
            js << "]}";
            send_http(fd, 200, js.str());
            return;
        }
        for (std::string_view pfx : {"/v1/h3/artifacts/", "/v1/artifacts/"}) {
            if (method == "GET" && clean.starts_with(pfx) && clean.size() > pfx.size()) {
                const std::string jid(clean.substr(pfx.size()));
                JobArtifactSnapshot snap;
                bool found = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    auto it = jobs_.find(jid);
                    if (it != jobs_.end() && it->second) {
                        snap = make_artifact_snapshot(*it->second);
                        found = true;
                    }
                }
                if (!found) {
                    send_http(fd, 404, "{\"ok\":false,\"error\":\"job_not_found\"}");
                    return;
                }
                send_http(fd, 200, format_artifact_json(snap));
                return;
            }
        }

        // Job status lookup (queue jobs + H3ServerParityApi jobs)
        for (std::string_view pfx : {"/v1/h3/jobs/", "/v1/jobs/", "/v1/h3/status/"}) {
            if (method == "GET" && clean.starts_with(pfx) && clean.size() > pfx.size()) {
                std::string tail(clean.substr(pfx.size()));
                const bool want_artifacts = tail.ends_with("/artifacts");
                if (want_artifacts) tail.resize(tail.size() - std::string_view("/artifacts").size());
                if (want_artifacts) {
                    JobArtifactSnapshot snap;
                    bool found = false;
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        auto it = jobs_.find(tail);
                        if (it != jobs_.end() && it->second) {
                            snap = make_artifact_snapshot(*it->second);
                            found = true;
                        }
                    }
                    if (found) {
                        send_http(fd, 200, format_artifact_json(snap));
                        return;
                    }
                } else {
                    std::string status_json;
                    bool found = false;
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        auto it = jobs_.find(tail);
                        if (it != jobs_.end() && it->second) {
                            status_json = format_job_status_json(*it->second);
                            found = true;
                        }
                    }
                    if (found) {
                        send_http(fd, 200, status_json);
                        return;
                    }
                }
                const auto r = parity_api_.handle_get_job(tail);
                send_http(fd, r.status_code, r.body, r.content_type);
                return;
            }
        }

        const auto fallback = parity_api_.handle(method, clean, body);
        send_http(fd, fallback.status_code, fallback.body, fallback.content_type);
    }

    std::string host_, running_job_id_;
    uint16_t port_ = 8799, bound_port_ = 0;
    bool mock_worker_ = false;
    fs::path out_dir_, out_dir_canon_;
    std::string models_dir_, input_dir_, tokenizer_dir_;
    H3ServerParityApi parity_api_;
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::deque<std::string> fifo_;
    std::deque<std::string> completed_job_order_;
    std::unordered_map<std::string, std::shared_ptr<QueuedParityJob>> jobs_;
    uint64_t submit_counter_ = 0, exec_counter_ = 0;
    size_t completed_count_ = 0, error_count_ = 0;
    std::mutex http_mu_;
    std::condition_variable http_cv_;
    std::deque<int> client_fds_;
    std::vector<std::thread> http_workers_;
    std::thread worker_thread_, accept_thread_;
};

bool http_call(
    uint16_t port,
    const std::string& method,
    const std::string& path,
    const std::string& body,
    int& code,
    std::string& resp) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    sockaddr_in addr{AF_INET, htons(port), {}, {}};
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        return false;
    }
    std::string s = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    (void)::send(fd, s.data(), s.size(), 0);
    std::string raw;
    char buf[4096];
    for (ssize_t n = 0; (n = ::recv(fd, buf, sizeof(buf), 0)) > 0;) raw.append(buf, static_cast<size_t>(n));
    ::close(fd);
    size_t he = raw.find("\r\n\r\n");
    if (he == std::string::npos) return false;
    std::string proto;
    std::istringstream(raw.substr(0, he)) >> proto >> code;
    resp = raw.substr(he + 4);
    return true;
}

int run_self_test() {
    const fs::path scratch = r9700::default_scratch_dir("h3_server_selftest");
    H3SingleQueueServer srv("127.0.0.1", 0, true, scratch);
    if (!srv.start() || srv.bound_port() == 0) return 1;
    const uint16_t p = srv.bound_port();
    int code = 0;
    std::string body;

    if (!http_call(p, "GET", "/health", "", code, body) || code != 200 ||
        body.find("\"ok\"") == std::string::npos) {
        return 1;
    }
    if (!http_call(p, "GET", "/v1/h3/capabilities", "", code, body) || code != 200 ||
        body.find("\"lossless_only\":true") == std::string::npos ||
        body.find("\"17k+5\"") == std::string::npos) {
        return 1;
    }
    if (!http_call(p, "POST", "/v1/h3/plan",
                   "{\"mode\":\"t2va\",\"width\":960,\"height\":544,\"frames\":22,\"steps\":8,\"dense_steps\":2,\"twopass\":true,\"lock_audio\":true,\"prompt\":\"ocean waves\"}",
                   code, body) ||
        code != 200 || body.find("\"is_twopass\":true") == std::string::npos) {
        return 1;
    }
    if (!http_call(p, "POST", "/v1/h3/plan",
                   "{\"mode\":\"t2va\",\"frames\":5,\"prompt\":\"@/etc/passwd\"}",
                   code, body) ||
        code != 400) {
        return 1;
    }
    if (!http_call(p, "POST", "/v1/h3/plan",
                   "{\"mode\":\"t2va\",\"frames\":5,\"models_dir\":\"/tmp\",\"prompt\":\"x\"}",
                   code, body) ||
        code != 400) {
        return 1;
    }
    if (!http_call(p, "POST", "/v1/h3/submit",
                   "{\"mode\":\"t2va\",\"frames\":5,\"out_path\":\"../escape.mp4\",\"prompt\":\"x\"}",
                   code, body) ||
        code != 400) {
        return 1;
    }
    if (!http_call(p, "POST", "/v1/h3/submit",
                   "{\"mode\":\"t2va\",\"dit_model_path\":\"bad_int4.safetensors\",\"prompt\":\"x\"}",
                   code, body) ||
        code != 400) {
        return 1;
    }
    {
        int big_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (big_fd < 0) return 1;
        sockaddr_in addr{AF_INET, htons(p), {}, {}};
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::connect(big_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(big_fd);
            return 1;
        }
        const std::string hdr =
            "POST /v1/h3/plan HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2097152\r\nConnection: close\r\n\r\n";
        (void)::send(big_fd, hdr.data(), hdr.size(), MSG_NOSIGNAL);
        char rbuf[512];
        std::string rstr;
        for (ssize_t rn = 0; (rn = ::recv(big_fd, rbuf, sizeof(rbuf), 0)) > 0;) {
            rstr.append(rbuf, static_cast<size_t>(rn));
        }
        ::close(big_fd);
        int rcode = 0;
        std::string rproto;
        std::istringstream(rstr) >> rproto >> rcode;
        if (rcode != 413) return 1;
    }
    if (!http_call(p, "GET", "/v1/status", "", code, body) || code != 200 ||
        body.find("\"queue_length\":0") == std::string::npos) {
        return 1;
    }

    std::vector<std::string> ids;
    for (int i = 0; i < 3; ++i) {
        const std::string req =
            "{\"mode\":\"t2va\",\"width\":320,\"height\":192,\"frames\":5,\"steps\":2,\"prompt\":\"p" +
            std::to_string(i) + "\"}";
        if (!http_call(p, "POST", "/v1/h3/submit", req, code, body) || code != 200) return 1;
        ids.push_back(extract_json_str(body, "job_id"));
    }

    uint64_t prev_end = 0;
    for (int i = 0; i < 3; ++i) {
        bool done = false;
        for (int poll = 0; poll < 150 && !done; ++poll) {
            if (!http_call(p, "GET", "/v1/h3/jobs/" + ids[static_cast<size_t>(i)], "", code, body) || code != 200) {
                return 1;
            }
            if (extract_json_str(body, "status") == "done") {
                const uint64_t st_us = static_cast<uint64_t>(extract_json_i64(body, "start_us", 0));
                const uint64_t en_us = static_cast<uint64_t>(extract_json_i64(body, "end_us", 0));
                if (extract_json_i64(body, "exec_seq", 0) != i + 1 || st_us < prev_end ||
                    extract_json_str(body, "output_path").empty()) {
                    return 1;
                }
                prev_end = en_us;
                done = true;
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        if (!done) return 1;
        if (!http_call(p, "GET", "/v1/h3/artifacts/" + ids[static_cast<size_t>(i)], "", code, body) ||
            code != 200 || body.find("\"output_exists\":true") == std::string::npos) {
            return 1;
        }
    }
    srv.stop();
    std::error_code ec;
    fs::remove_all(scratch, ec);
    std::cout << "[PASS] h3_server --self-test on 127.0.0.1:" << p
              << " (capabilities/plan/submit/status/artifacts/security + FIFO x3 verified, pure CPU)\n";
    return 0;
}

std::atomic<bool> g_shutdown_requested{false};

void handle_shutdown_signal(int) noexcept {
    g_shutdown_requested.store(true, std::memory_order_relaxed);
}

bool parse_port_strict(const std::string& raw, uint16_t& out_port) {
    if (raw.empty() || raw[0] == '-' || raw[0] == '+') return false;
    char* endp = nullptr;
    errno = 0;
    long v = std::strtol(raw.c_str(), &endp, 10);
    if (errno != 0 || endp == raw.c_str() || *endp != '\0' || v < 1 || v > 65535) return false;
    out_port = static_cast<uint16_t>(v);
    return true;
}

void print_server_usage(std::ostream& os) {
    os << "Usage: h3_server [--host 127.0.0.1] [--port 8799] [--output-dir dir] [--input-dir dir] "
       << "[--models-dir dir] [--tokenizer-dir dir] [--mock-worker] [--self-test]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    std::string host = "127.0.0.1";
    uint16_t port = 8799;
    bool mock_worker = false, self_test = false;
    fs::path out_dir = "build/renders";
    std::string models_dir = r9700::default_models_dir();
    std::string input_dir;
    std::string tokenizer_dir;
    if (const char* env_in = std::getenv("H3_SERVER_INPUT_DIR"); env_in && env_in[0] != '\0') {
        input_dir = env_in;
    }
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i] ? argv[i] : "";
        std::string val;
        bool has_eq = false;
        if (a.rfind("--", 0) == 0) {
            const size_t eq = a.find('=');
            if (eq != std::string::npos) {
                val = a.substr(eq + 1);
                a = a.substr(0, eq);
                has_eq = true;
            }
        }
        auto take_val = [&](std::string& dst) -> bool {
            if (has_eq) {
                dst = val;
                return !dst.empty();
            }
            if (i + 1 >= argc || !argv[i + 1]) return false;
            dst = argv[++i];
            return !dst.empty();
        };
        if (a == "--mock-worker" && !has_eq) {
            mock_worker = true;
        } else if (a == "--self-test" && !has_eq) {
            self_test = true;
        } else if (a == "--help" || a == "-h") {
            print_server_usage(std::cout);
            return 0;
        } else if (a == "--host") {
            if (!take_val(host)) {
                std::cerr << "Error: missing value for --host\n";
                return 2;
            }
        } else if (a == "--port") {
            std::string ps;
            if (!take_val(ps) || !parse_port_strict(ps, port)) {
                std::cerr << "Error: invalid --port (expected integer in [1, 65535])\n";
                return 2;
            }
        } else if (a == "--output-dir" || a == "--out-dir") {
            std::string od;
            if (!take_val(od)) {
                std::cerr << "Error: missing value for " << a << "\n";
                return 2;
            }
            out_dir = od;
        } else if (a == "--input-dir") {
            if (!take_val(input_dir)) {
                std::cerr << "Error: missing value for --input-dir\n";
                return 2;
            }
        } else if (a == "--models-dir") {
            if (!take_val(models_dir)) {
                std::cerr << "Error: missing value for --models-dir\n";
                return 2;
            }
        } else if (a == "--tokenizer-dir") {
            if (!take_val(tokenizer_dir)) {
                std::cerr << "Error: missing value for --tokenizer-dir\n";
                return 2;
            }
        } else {
            std::cerr << "Error: unknown option: " << (argv[i] ? argv[i] : "") << "\n";
            print_server_usage(std::cerr);
            return 2;
        }
    }
    if (self_test) return run_self_test();

    struct sigaction sa{};
    sa.sa_handler = handle_shutdown_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    (void)::sigaction(SIGINT, &sa, nullptr);
    (void)::sigaction(SIGTERM, &sa, nullptr);

    H3SingleQueueServer srv(host, port, mock_worker, out_dir, models_dir, input_dir, tokenizer_dir);
    if (!srv.start()) {
        std::cerr << "Failed to start h3_server on " << host << ":" << port << "\n";
        return 1;
    }
    std::cout << "h3_server listening on http://" << host << ":" << srv.bound_port()
              << " (FIFO single-queue + Tier-1 Parity API)\n";
    while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    srv.stop();
    return 0;
}
