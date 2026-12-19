#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace r9700::models::h3 {

inline constexpr float VISUAL_COND_TIMESTEP = 0.999f;
inline constexpr float AUDIO_COND_TIMESTEP = 1.0f;
inline constexpr float MIN_SIGMA_CLAMP = 1e-6f;

struct H3SampleConfig {
    int32_t steps = 20;
    float denoise = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;      // First dense_steps run Dense attention; remaining run Spark
    float spark_topk = 0.20f;
    bool lock_audio = false;      // true: audio stays at audio_init, only acts as t_a=1.0 condition
    bool reuse_kv = false;        // Experimental approximate static-prefix KV reuse (off by default; not lossless in bidirectional DiT; forced false when cfg_scale > 1.0f)
};

// Per-step timestep & AdaLN table index mapping (each index is in [0, unique_t.size()) or -1 if unused).
// Note: in H3DiTBlock, mod_row = idx * 3 + modality_tag (0=text, 1=audio, 2=video).
struct H3StepTimestepMap {
    int32_t step = 0;
    float sigma_v = 0.0f;
    float sigma_v_next = 0.0f;
    float sigma_a = 0.0f;
    float sigma_a_next = 0.0f;
    float t_v = 0.0f;
    float t_a = 0.0f;
    float t_vcond = VISUAL_COND_TIMESTEP;
    float t_acond = AUDIO_COND_TIMESTEP;
    int32_t idx_v = -1;
    int32_t idx_a = -1;
    int32_t idx_vcond = -1;
    int32_t idx_acond = -1;
};

struct H3TimestepSchedule {
    std::vector<float> sigmas_v;              // [steps + 1], ending in 0.0f
    std::vector<float> sigmas_a;              // [steps + 1], mapped via time_shift_sigma
    std::vector<float> unique_t;              // Sorted ascending unique timesteps for H3AdalnPrecomputer
    std::vector<H3StepTimestepMap> step_maps; // [steps]
};

// Step context passed to StepVelocityFn during H3Sampler::sample.
struct H3StepContext {
    int32_t step = 0;
    int32_t total_steps = 0;
    bool use_spark = false;
    float spark_topk = 0.20f;
    bool lock_audio = false;
    bool reuse_kv = false;        // Experimental approximate KV reuse flag (off by default; forced false when cfg_scale > 1.0f)
    H3StepTimestepMap tmap{};
};

// Callback predicting native-stream velocities (v_pred_video, v_pred_audio) matching ComfyUI _forward (-out).
// Buffers video_x / audio_x / v_pred_video / v_pred_audio may reside on host or device as agreed by caller,
// provided custom buffer ops (or default host F32 ops) match.
using StepVelocityFn = std::function<bool(
    const H3StepContext& ctx,
    const float* video_x,
    const float* audio_x,
    float* v_pred_video,
    float* v_pred_audio,
    std::string* err)>;

// Optional custom vector math hooks so H3Sampler can drive either CPU F32 buffers or GPU device buffers
// without touching HIP runtime directly.
struct H3BufferOps {
    // dst[i] = a * x[i] + b * y[i]  (if y == nullptr or b == 0, dst[i] = a * x[i])
    std::function<void(float* dst, const float* x, float a, const float* y, float b, size_t n)> lincomb;
    // dst[i] = src[i]
    std::function<void(float* dst, const float* src, size_t n)> copy;

    static H3BufferOps host_f32();
};

// Closed-form flow shift conversion matching ComfyUI/comfy/ldm/minimax/model.py::time_shift_sigma.
double time_shift_sigma(double sigma, double from_shift, double to_shift);

// Exact ComfyUI ModelSamplingDiscreteFlow(shift=shift_v, timesteps=1000) + SimpleScheduler + denoise slicing.
std::vector<float> build_simple_sigmas(int32_t steps, float denoise = 1.0f, float shift_v = 12.0f);

// Collect sorted unique timesteps across all steps and build per-step (idx_v, idx_a, idx_vcond, idx_acond).
H3TimestepSchedule collect_unique_timesteps(
    const std::vector<float>& sigmas_v,
    float shift_v = 12.0f,
    float shift_a = 3.0f,
    bool lock_audio = false,
    bool has_visual_cond = true,
    bool has_audio_cond = true);

// Single Dual-Clock Euler update on host F32 buffers ( algebraically identical to ModelSamplingAV carry step ).
void euler_step_av(
    float* video_x,
    const float* v_pred_video,
    size_t video_numel,
    float sigma_v,
    float sigma_v_next,
    float* audio_x,
    const float* v_pred_audio,
    size_t audio_numel,
    float sigma_a,
    float sigma_a_next,
    bool lock_audio = false);

class H3Sampler {
public:
    // Run full Dual-Clock Euler sampling loop.
    // - If explicit_sigmas_v is non-empty, uses it directly (must have size >= 2); otherwise calls build_simple_sigmas.
    // - video_init may be nullptr when cfg.denoise >= 0.9999f.
    // - audio_init may be nullptr when cfg.denoise >= 0.9999f && !cfg.lock_audio.
    static bool sample(
        const H3SampleConfig& cfg,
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
        bool has_audio_cond = true,
        const H3BufferOps& ops = H3BufferOps::host_f32());

    // Convenience overload allocating internal host scratch buffers for v_pred.
    static bool sample_host(
        const H3SampleConfig& cfg,
        const std::vector<float>& explicit_sigmas_v,
        const float* video_noise,
        const float* video_init,
        float* video_out,
        size_t video_numel,
        const float* audio_noise,
        const float* audio_init,
        float* audio_out,
        size_t audio_numel,
        const StepVelocityFn& step_fn,
        std::string* err = nullptr,
        bool has_visual_cond = true,
        bool has_audio_cond = true);
};

} // namespace r9700::models::h3
