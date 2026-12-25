// sampler.hpp — Euler / res_multistep sampler scheduler (pure host C++20).
//
// On-aligns xuan src/models/h3/h3_sampler.cpp and ComfyUI
// ModelSamplingDiscreteFlow / SimpleScheduler / KSampler.
// Dual-clock: video sigma_v and audio sigma_a shift independently
// (shift_v / shift_a), t = 1 - sigma. Euler update:
//   x_next = x + (sigma_next - sigma) * v_pred.
// CFG is applied by the caller's step velocity function; this module only
// drives the sigma schedule and the latent update, keeping audio locked
// (bit-exact with B1) when lock_audio=true.
//
// Original code, Apache-2.0. Compiles with any C++20 compiler; no GPU required.
#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <functional>

namespace xpu_missing {

struct SamplerConfig {
    int32_t steps = 20;
    float denoise = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    bool lock_audio = false;
    bool reuse_kv = false;
    std::string sampler = "euler";   // euler | heun | res_multistep
};

struct StepTimestepMap {
    int32_t step = 0;
    float sigma_v = 0.0f;
    float sigma_v_next = 0.0f;
    float sigma_a = 0.0f;
    float sigma_a_next = 0.0f;
    float t_v = 0.0f;
    float t_a = 0.0f;
    float t_vcond = 0.999f;
    float t_acond = 1.0f;
    int32_t idx_v = -1;
    int32_t idx_a = -1;
    int32_t idx_vcond = -1;
    int32_t idx_acond = -1;
};

// Sampler callback: predicts velocity for the current step.
//   ctx        : step metadata (sigma/timesteps)
//   is_uncond  : true for the unconditional (negative) branch of CFG
//   video_x    : current video latent [B,24,T,H/16,W/16] f32 (device or host)
//   audio_x    : current audio latent [B,32,2,T_a] f32
//   out_vv / out_va : write predicted velocity here (same shape as inputs)
// Returns false on error.
using StepVelocityFn = std::function<bool(
    const StepTimestepMap& ctx,
    bool is_uncond,
    const float* video_x,
    const float* audio_x,
    float* out_vv,
    float* out_va,
    std::string* err)>;

class SamplerScheduler {
public:
    SamplerScheduler() = default;
    ~SamplerScheduler() = default;
    SamplerScheduler(const SamplerScheduler&) = delete;
    SamplerScheduler& operator=(const SamplerScheduler&) = delete;

    // Build sigma schedule + per-step timestep map (CPU).
    // Mirrors xuan build_simple_sigmas + collect_unique_timesteps.
    bool build_schedule(const SamplerConfig& cfg,
                        std::vector<float>& sigmas_v,
                        std::vector<float>& sigmas_a,
                        std::vector<StepTimestepMap>& step_maps,
                        std::string* err = nullptr);

    // Single Dual-Clock Euler update on host buffers (algebraically identical to
    // ComfyUI ModelSamplingAV carry step).
    bool euler_step(float* video_x,
                    const float* v_pred_video,
                    size_t video_numel,
                    float sigma_v,
                    float sigma_v_next,
                    float* audio_x,
                    const float* v_pred_audio,
                    size_t audio_numel,
                    float sigma_a,
                    float sigma_a_next,
                    bool lock_audio = false,
                    std::string* err = nullptr);

    // Full sampling loop driver. Calls step_fn per step; step_fn predicts
    // velocity into v_pred scratch buffers; then we Euler-update in place.
    // video_out / audio_out are initialized in place (noise -> latents).
    bool sample(const SamplerConfig& cfg,
                const std::vector<float>& explicit_sigmas_v,
                const float* video_noise,
                const float* video_init,
                float* video_out,
                float* v_pred_video_scratch,
                size_t video_numel,
                const float* audio_noise,
                const float* audio_init,
                float* audio_out,
                float* v_pred_audio_scratch,
                size_t audio_numel,
                const StepVelocityFn& step_fn,
                std::string* err = nullptr,
                bool has_visual_cond = true,
                bool has_audio_cond = true);

    int32_t total_steps() const { return static_cast<int32_t>(step_maps_.size()); }
    const std::vector<StepTimestepMap>& step_maps() const { return step_maps_; }
    const std::vector<float>& sigmas_v() const { return sigmas_v_; }
    const std::vector<float>& sigmas_a() const { return sigmas_a_; }

private:
    std::vector<float> build_discrete_flow_table_1000(float shift_v);
    std::vector<float> simple_scheduler_from_table(const std::vector<float>& table,
                                                   int32_t steps);
    int32_t find_timestep_index(const std::vector<float>& unique_t, float val);
    float time_shift_sigma(float sigma, float from_shift, float to_shift);

    std::vector<float> sigmas_v_;
    std::vector<float> sigmas_a_;
    std::vector<float> unique_t_;
    std::vector<StepTimestepMap> step_maps_;
};

}  // namespace xpu_missing
