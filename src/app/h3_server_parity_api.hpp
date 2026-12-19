#pragma once

#include "app/h3_parity_cli_args.hpp"
#include "app/h3_release_manifest.hpp"
#include "app/h3_tier1_parity_bridge.hpp"
#include "r9700/paths.hpp"

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace r9700::app {

struct ServerParityModelAssetStatus {
    std::string role;
    std::string path;
    bool exists = false;
    bool lossless_allowed = true;
    uint64_t size_bytes = 0;
};

struct ServerParityCapabilities {
    std::string schema_version = "h3.server.capabilities.v1";
    std::string models_dir = r9700::default_models_dir();
    bool models_dir_exists = false;
    bool lossless_only = true;
    bool reject_int4 = true;
    bool reject_awq = true;
    bool reject_gptq = true;
    int32_t spatial_alignment = 32;
    int32_t min_frames = 5;
    int32_t frame_stride = 17;
    std::string temporal_formula = "17k+5";
    bool dit_probed = false;
    int32_t dit_num_layers = 0;
    int32_t dit_hidden_size = 0;
    bool dit_has_int8_convrot = false;
    std::vector<std::string> tier1_modes;
    std::vector<ServerParityModelAssetStatus> assets;
};

struct ServerParityApiConfig {
    std::string models_dir = r9700::default_models_dir();
    std::string tokenizer_dir;
    std::string out_dir;
    std::string input_dir;
    std::string dit_model_path;
    std::string qwen_model_path;
    std::string video_vae_path;
    std::string audio_vae_path;
    std::string image_vae_path;
    std::string upscaler_3d_path;
    size_t max_retained_jobs = 1024;
    Tier1BridgeConfig bridge_config{};
};

struct ServerHttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

struct ServerHttpResponse {
    int status_code = 200;
    std::string content_type = "application/json";
    std::string body;
};

struct ServerParityJobRecord {
    std::string job_id;
    std::string status;
    std::string mode;
    bool is_twopass = false;
    bool dry_run = false;
    int64_t created_unix_ms = 0;
    double total_elapsed_ms = 0.0;
    std::string error_code;
    std::string error_message;
    ReleaseManifest release_manifest{};
    std::string job_json;
};

class H3ServerParityApi {
public:
    explicit H3ServerParityApi(ServerParityApiConfig cfg = {});
    ~H3ServerParityApi() = default;

    H3ServerParityApi(const H3ServerParityApi&) = delete;
    H3ServerParityApi& operator=(const H3ServerParityApi&) = delete;

    const ServerParityApiConfig& config() const noexcept { return cfg_; }

    ServerParityCapabilities probe_capabilities() const;

    ServerHttpResponse handle_request(const ServerHttpRequest& req);
    ServerHttpResponse handle(
        std::string_view method,
        std::string_view path,
        std::string_view body = {});

    ServerHttpResponse handle_get_capabilities() const;
    ServerHttpResponse handle_post_plan(std::string_view json_body) const;
    ServerHttpResponse handle_post_render(std::string_view json_body);
    ServerHttpResponse handle_get_job(std::string_view job_id) const;

    bool prepare_http_plan(
        std::string_view json_body,
        const std::string& default_job_stem,
        FullModeExecutionPlan& out_plan,
        std::string* err = nullptr) const;

    bool get_job_record(std::string_view job_id, ServerParityJobRecord& out_record) const;
    size_t job_count() const;

private:
    void apply_default_paths(ParityCliRequest& req) const;
    bool validate_and_confine_http_paths(
        ParityCliRequest& req,
        const std::string& default_job_stem,
        std::string* err) const;
    static ReleaseManifest build_release_manifest_summary(
        const std::string& job_id,
        const FullModeExecutionPlan& plan,
        const Tier1BridgeResult& bridge_res);

    ServerParityApiConfig cfg_{};
    mutable std::mutex mu_;
    uint64_t next_job_seq_ = 1;
    std::deque<std::string> job_order_;
    std::unordered_map<std::string, ServerParityJobRecord> jobs_;
};

std::string serialize_capabilities_json(const ServerParityCapabilities& caps);

}  // namespace r9700::app
