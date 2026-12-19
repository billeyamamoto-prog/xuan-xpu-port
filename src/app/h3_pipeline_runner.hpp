#pragma once

#include "app/h3_cli.hpp"

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace r9700::app {

struct StageExecResult {
    std::string stage_id;
    uint32_t stage_index = 0;
    bool enabled = false;
    bool executed = false;
    bool succeeded = false;
    bool vmm_released = false;
    uint64_t post_free_delta_mib = 0;
    double elapsed_ms = 0.0;
};

struct PipelineRunReport {
    uint64_t run_sequence = 0;
    bool completed = false;
    uint64_t max_observed_delta_mib = 0;
    std::vector<std::string> executed_stage_ids;
    std::vector<std::string> released_stage_ids;
    std::vector<StageExecResult> stage_results;
};

using StageRunFn = std::function<bool(const RenderCliOptions& opts,
                                      const FullPipelinePlan& plan,
                                      const PipelineStagePlan& stage,
                                      std::string* err)>;
using StageReleaseVmmFn = std::function<bool(const PipelineStagePlan& stage, std::string* err)>;
using QueryVramDeltaFn = std::function<uint64_t(const PipelineStagePlan& stage)>;
using ServeLoopFn = std::function<int(const ServeCliOptions& opts, std::string* err)>;

struct StageBackendCallbacks {
    StageRunFn run_stage_a_qwen;
    StageRunFn run_stage_b_dit;
    StageRunFn run_stage_c_upscale;
    StageRunFn run_stage_d_vae_mux;
    StageReleaseVmmFn release_stage_vmm;
    QueryVramDeltaFn query_vram_delta_mib;
    ServeLoopFn run_serve_loop;
    bool require_disk_files_in_job = false;
};

void set_active_stage_backends(const StageBackendCallbacks* callbacks);
bool has_active_stage_backends();
std::mutex& shared_gpu_serial_mutex();

bool parse_render_job_request_json(const std::string& req_json,
                                   const std::string& out_path,
                                   RenderCliOptions& out_opts,
                                   bool* out_require_disk_files = nullptr,
                                   std::string* err = nullptr);

bool run_staged_pipeline(const RenderCliOptions& opts,
                         const FullPipelinePlan& plan,
                         const StageBackendCallbacks& callbacks,
                         PipelineRunReport& report,
                         std::string* err = nullptr);

int execute_full_h3_render(const RenderCliOptions& opts,
                           const FullPipelinePlan& plan,
                           std::string* err);

int execute_full_h3_serve(const ServeCliOptions& opts,
                          std::string* err);

bool execute_full_h3_render_job(const std::string& req_json,
                                const std::string& out_path,
                                std::string* err);

}  // namespace r9700::app
