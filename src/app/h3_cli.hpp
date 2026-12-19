#pragma once

#include "r9700/paths.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace r9700::app {

inline constexpr const char* kH3CliVersion = "0.3.0-rocm10";
inline std::string default_models_dir() { return r9700::default_models_dir(); }

inline constexpr uint64_t kVmmStageGranularityBytes = 2ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMaxStageVramSafeMiB = 30720;   // 30 GiB hard ceiling on 32 GiB R9700
inline constexpr uint64_t kStageABudgetLimitMiB = 29696;  // 29 GiB Qwen3-VL 32B INT8 ConvRot
inline constexpr uint64_t kStageBBudgetLimitMiB = 28672;  // 28 GiB MiniMax-H3 50L DiT INT8 ConvRot
inline constexpr uint64_t kStageCBudgetLimitMiB = 8192;   // 8 GiB 3D Latent Upscaler BF16
inline constexpr uint64_t kStageDBudgetLimitMiB = 18432;  // 18 GiB Video VAE + Audio VAE + MP4 Mux
inline constexpr uint64_t kMaxPostFreeDeltaMiB = 32;      // VmmPool post-release residual gate

inline constexpr int kExitOk = 0;
inline constexpr int kExitInvalidOrUnsafe = 2;
inline constexpr int kExitGpuPipelineDisabled = 3;

enum class CliSubcommand {
    None = 0,
    Help,
    Version,
    Render,
    Serve,
    Doctor,
};

enum class ResolutionMode {
    Res544p = 0,
    Res1088p,
    Res544pPlus1088p,
};

enum class VideoVaeMode {
    Fp16 = 0,
    Int8ConvRot,
};

struct ModelPathOverrides {
    std::string qwen3vl_path;
    std::string dit_path;
    std::string upscaler_path;
    std::string video_vae_path;
    std::string audio_vae_path;
};

struct RenderCliOptions {
    std::string prompt_raw;
    std::string prompt_text;
    std::vector<std::string> refs;
    std::string out_path = "build/h3_out.mp4";
    ResolutionMode resolution = ResolutionMode::Res544pPlus1088p;
    uint64_t seed = 42;
    int32_t steps = 20;
    bool has_dense_steps = false;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    bool reuse_kv = false;
    VideoVaeMode video_vae_mode = VideoVaeMode::Fp16;
    std::string models_dir = r9700::default_models_dir();
    bool plan_only = false;
    bool dry_run = false;
    bool json = false;
    ModelPathOverrides overrides;
};

struct ServeCliOptions {
    std::string host = "127.0.0.1";
    uint16_t port = 8799;
    std::string out_dir = "build/renders";
    std::string models_dir = r9700::default_models_dir();
    bool mock_worker = false;
};

struct DoctorCliOptions {
    std::string models_dir = r9700::default_models_dir();
    bool json = false;
};

struct ParsedCli {
    CliSubcommand subcommand = CliSubcommand::None;
    RenderCliOptions render;
    ServeCliOptions serve;
    DoctorCliOptions doctor;
};

struct ModelArtifactCheck {
    std::string role;
    std::string path;
    std::string precision;
    bool required = true;
    bool exists = false;
    bool header_lossless_ok = false;
    uint64_t size_bytes = 0;
    std::string detail;
};

struct PipelineStagePlan {
    std::string stage_id;
    uint32_t stage_index = 0;
    std::string stage_name;
    bool enabled = true;
    uint64_t vram_budget_mib = 0;
    uint64_t vram_limit_mib = 0;
    uint64_t vmm_mapped_bytes = 0;
    bool release_stage_on_exit = false;
    uint64_t post_release_active_mib = 0;
    uint64_t max_post_free_delta_mib = kMaxPostFreeDeltaMiB;
    std::vector<std::string> model_paths;
    std::string notes;
};

struct FullPipelinePlan {
    ResolutionMode resolution = ResolutionMode::Res544pPlus1088p;
    VideoVaeMode video_vae_mode = VideoVaeMode::Fp16;
    bool reuse_kv = false;
    uint64_t seed = 42;
    int32_t steps = 20;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    std::string out_path;
    std::string models_dir;
    uint64_t peak_concurrent_vram_mib = 0;
    uint64_t cumulative_staged_vram_mib = 0;
    uint64_t max_safe_vram_mib = kMaxStageVramSafeMiB;
    uint64_t max_post_free_delta_mib = kMaxPostFreeDeltaMiB;
    bool strict_serial_vmm = true;
    bool lossless_verified = false;
    std::vector<ModelArtifactCheck> models;
    std::vector<PipelineStagePlan> stages;
};

const char* resolution_mode_name(ResolutionMode m);
const char* video_vae_mode_name(VideoVaeMode m);
bool contains_forbidden_quant_token(const std::string& text, std::string* hit = nullptr);

bool parse_h3_cli(int argc, const char* const* argv, ParsedCli& out, std::string* err = nullptr);
bool parse_h3_cli_args(const std::vector<std::string>& args, ParsedCli& out, std::string* err = nullptr);

bool discover_lossless_models(const std::string& models_dir,
                              VideoVaeMode vae_mode,
                              const ModelPathOverrides& overrides,
                              bool require_Upscaler,
                              bool require_disk_files,
                              std::vector<ModelArtifactCheck>& out_models,
                              std::string* err = nullptr);

bool build_full_pipeline_plan(const RenderCliOptions& opts,
                              bool require_disk_files,
                              FullPipelinePlan& out_plan,
                              std::string* err = nullptr);

bool validate_full_pipeline_plan(const FullPipelinePlan& plan, std::string* err = nullptr);
std::string format_pipeline_plan_json(const FullPipelinePlan& plan);
std::string format_pipeline_plan_text(const FullPipelinePlan& plan);

int run_h3_cli(int argc, const char* const* argv);

}  // namespace r9700::app
