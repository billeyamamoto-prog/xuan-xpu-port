#include "models/h3/h3_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace r9700::models::h3 {

namespace {

// Exact ComfyUI time_snr_shift in FP32 matching ModelSamplingDiscreteFlow.sigma()
inline float time_snr_shift_f32(float alpha, float t) {
    if (alpha == 1.0f) {
        return t;
    }
    return (alpha * t) / (1.0f + (alpha - 1.0f) * t);
}

// Build the 1000-entry DiscreteFlow sigma table in FP32 matching:
// ts = self.sigma((torch.arange(1, timesteps + 1, 1) / timesteps) * multiplier)
std::vector<float> build_discrete_flow_table_1000(float shift_v) {
    constexpr int32_t kTimesteps = 1000;
    constexpr float kMultiplier = 1000.0f;
    std::vector<float> table(kTimesteps);
    for (int32_t k = 1; k <= kTimesteps; ++k) {
        const float frac = static_cast<float>(k) / static_cast<float>(kTimesteps);
        const float ts = frac * kMultiplier;
        const float t = ts / kMultiplier;
        table[static_cast<size_t>(k - 1)] = time_snr_shift_f32(shift_v, t);
    }
    return table;
}

std::vector<float> simple_scheduler_from_table(const std::vector<float>& table, int32_t steps) {
    if (steps <= 0 || table.empty()) {
        return {};
    }
    std::vector<float> sigs;
    sigs.reserve(static_cast<size_t>(steps) + 1);
    const double ss = static_cast<double>(table.size()) / static_cast<double>(steps);
    const int32_t n = static_cast<int32_t>(table.size());
    for (int32_t x = 0; x < steps; ++x) {
        const int32_t offset_from_end = 1 + static_cast<int32_t>(static_cast<double>(x) * ss);
        int32_t idx = n - offset_from_end;
        idx = std::clamp(idx, 0, n - 1);
        sigs.push_back(table[static_cast<size_t>(idx)]);
    }
    sigs.push_back(0.0f);
    return sigs;
}

int32_t find_timestep_index(const std::vector<float>& unique_t, float val) {
    auto it = std::lower_bound(unique_t.begin(), unique_t.end(), val);
    if (it != unique_t.end() && *it == val) {
        return static_cast<int32_t>(it - unique_t.begin());
    }
    // Fallback nearest match if minor FP rounding ever occurs
    int32_t best = -1;
    float best_diff = 1e30f;
    for (size_t i = 0; i < unique_t.size(); ++i) {
        const float d = std::fabs(unique_t[i] - val);
        if (d < best_diff) {
            best_diff = d;
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

} // namespace

H3BufferOps H3BufferOps::host_f32() {
    H3BufferOps ops;
    ops.lincomb = [](float* dst, const float* x, float a, const float* y, float b, size_t n) {
        if (n == 0) return;
        if (y == nullptr || b == 0.0f) {
            for (size_t i = 0; i < n; ++i) {
                dst[i] = a * x[i];
            }
        } else if (a == 1.0f) {
            for (size_t i = 0; i < n; ++i) {
                dst[i] = x[i] + b * y[i];
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                dst[i] = a * x[i] + b * y[i];
            }
        }
    };
    ops.copy = [](float* dst, const float* src, size_t n) {
        if (n == 0 || dst == src) return;
        std::memcpy(dst, src, n * sizeof(float));
    };
    return ops;
}

double time_shift_sigma(double sigma, double from_shift, double to_shift) {
    // Matches ComfyUI/comfy/ldm/minimax/model.py::time_shift_sigma
    const double denom_from = from_shift + sigma * (1.0 - from_shift);
    if (denom_from == 0.0) {
        return 0.0;
    }
    const double base = sigma / denom_from;
    const double denom_to = 1.0 + (to_shift - 1.0) * base;
    if (denom_to == 0.0) {
        return 0.0;
    }
    return (to_shift * base) / denom_to;
}

std::vector<float> build_simple_sigmas(int32_t steps, float denoise, float shift_v) {
    if (steps <= 0 || denoise <= 0.0f) {
        return {};
    }
    const std::vector<float> table = build_discrete_flow_table_1000(shift_v);
    if (denoise > 0.9999f) {
        return simple_scheduler_from_table(table, steps);
    }
    const int32_t new_steps = static_cast<int32_t>(static_cast<float>(steps) / denoise);
    if (new_steps <= 0) {
        return {};
    }
    const std::vector<float> full_sigmas = simple_scheduler_from_table(table, std::max(new_steps, steps));
    const size_t tail_len = static_cast<size_t>(steps) + 1;
    if (full_sigmas.size() <= tail_len) {
        return full_sigmas;
    }
    return std::vector<float>(full_sigmas.end() - static_cast<std::ptrdiff_t>(tail_len), full_sigmas.end());
}

H3TimestepSchedule collect_unique_timesteps(
    const std::vector<float>& sigmas_v,
    float shift_v,
    float shift_a,
    bool lock_audio,
    bool has_visual_cond,
    bool has_audio_cond) {
    H3TimestepSchedule sched;
    sched.sigmas_v = sigmas_v;
    sched.sigmas_a.resize(sigmas_v.size(), 0.0f);
    for (size_t i = 0; i < sigmas_v.size(); ++i) {
        const double sv = static_cast<double>(sigmas_v[i]);
        sched.sigmas_a[i] = (sv <= 0.0)
            ? 0.0f
            : static_cast<float>(time_shift_sigma(sv, static_cast<double>(shift_v), static_cast<double>(shift_a)));
    }

    if (sigmas_v.size() < 2) {
        if (has_visual_cond) sched.unique_t.push_back(VISUAL_COND_TIMESTEP);
        if (has_audio_cond || lock_audio) sched.unique_t.push_back(AUDIO_COND_TIMESTEP);
        std::sort(sched.unique_t.begin(), sched.unique_t.end());
        sched.unique_t.erase(std::unique(sched.unique_t.begin(), sched.unique_t.end()), sched.unique_t.end());
        return sched;
    }

    const int32_t num_steps = static_cast<int32_t>(sigmas_v.size() - 1);
    sched.step_maps.resize(static_cast<size_t>(num_steps));
    sched.unique_t.reserve(static_cast<size_t>(num_steps) * 2 + 4);

    if (has_visual_cond) {
        sched.unique_t.push_back(VISUAL_COND_TIMESTEP);
    }
    if (has_audio_cond || lock_audio) {
        sched.unique_t.push_back(AUDIO_COND_TIMESTEP);
    }

    for (int32_t s = 0; s < num_steps; ++s) {
        auto& m = sched.step_maps[static_cast<size_t>(s)];
        m.step = s;
        m.sigma_v = sigmas_v[static_cast<size_t>(s)];
        m.sigma_v_next = sigmas_v[static_cast<size_t>(s + 1)];
        m.sigma_a = sched.sigmas_a[static_cast<size_t>(s)];
        m.sigma_a_next = sched.sigmas_a[static_cast<size_t>(s + 1)];

        // Matches MiniMaxH3Model._forward: sigma_v = (timestep / 1000.0).float().clamp(min=1e-6)
        const float sv_clamped = std::max(m.sigma_v, MIN_SIGMA_CLAMP);
        const float sa_clamped = static_cast<float>(
            time_shift_sigma(static_cast<double>(sv_clamped),
                             static_cast<double>(shift_v),
                             static_cast<double>(shift_a)));

        m.t_v = 1.0f - sv_clamped;
        m.t_a = lock_audio ? AUDIO_COND_TIMESTEP : (1.0f - sa_clamped);
        m.t_vcond = std::max(m.t_v, VISUAL_COND_TIMESTEP);
        m.t_acond = std::max(m.t_a, AUDIO_COND_TIMESTEP);

        sched.unique_t.push_back(m.t_v);
        sched.unique_t.push_back(m.t_a);
        if (has_visual_cond) {
            sched.unique_t.push_back(m.t_vcond);
        }
        if (has_audio_cond) {
            sched.unique_t.push_back(m.t_acond);
        }
    }

    std::sort(sched.unique_t.begin(), sched.unique_t.end());
    sched.unique_t.erase(std::unique(sched.unique_t.begin(), sched.unique_t.end()), sched.unique_t.end());

    for (auto& m : sched.step_maps) {
        m.idx_v = find_timestep_index(sched.unique_t, m.t_v);
        m.idx_a = find_timestep_index(sched.unique_t, m.t_a);
        m.idx_vcond = has_visual_cond ? find_timestep_index(sched.unique_t, m.t_vcond) : -1;
        m.idx_acond = (has_audio_cond || lock_audio) ? find_timestep_index(sched.unique_t, m.t_acond) : -1;
    }

    return sched;
}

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
    bool lock_audio) {
    const float dt_v = sigma_v_next - sigma_v;
    for (size_t i = 0; i < video_numel; ++i) {
        video_x[i] += dt_v * v_pred_video[i];
    }
    if (!lock_audio && audio_x != nullptr && v_pred_audio != nullptr) {
        const float dt_a = sigma_a_next - sigma_a;
        for (size_t i = 0; i < audio_numel; ++i) {
            audio_x[i] += dt_a * v_pred_audio[i];
        }
    }
}

bool H3Sampler::sample(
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
    std::string* err,
    bool has_visual_cond,
    bool has_audio_cond,
    const H3BufferOps& ops) {
    if (!step_fn) {
        if (err) *err = "H3Sampler::sample: step_fn callback is empty";
        return false;
    }
    if (!ops.lincomb || !ops.copy) {
        if (err) *err = "H3Sampler::sample: invalid H3BufferOps";
        return false;
    }
    if (video_numel > 0 && (video_noise == nullptr || video_out == nullptr || v_pred_video_scratch == nullptr)) {
        if (err) *err = "H3Sampler::sample: null video buffer pointer";
        return false;
    }
    if (audio_numel > 0 && (audio_out == nullptr || (!cfg.lock_audio && (audio_noise == nullptr || v_pred_audio_scratch == nullptr)))) {
        if (err) *err = "H3Sampler::sample: null audio buffer pointer";
        return false;
    }
    if (cfg.lock_audio && audio_numel > 0 && audio_init == nullptr) {
        if (err) *err = "H3Sampler::sample: lock_audio=true requires non-null audio_init";
        return false;
    }

    const std::vector<float> sigmas_v = explicit_sigmas_v.empty()
        ? build_simple_sigmas(cfg.steps, cfg.denoise, cfg.shift_v)
        : explicit_sigmas_v;

    if (sigmas_v.size() < 2) {
        if (err) *err = "H3Sampler::sample: sigma schedule must have at least 2 entries";
        return false;
    }

    const bool need_init_mix = (cfg.denoise < 0.9999f) || (sigmas_v[0] < 0.9999f);
    if (need_init_mix && video_numel > 0 && video_init == nullptr) {
        if (err) *err = "H3Sampler::sample: denoise < 1.0 requires non-null video_init";
        return false;
    }
    if (need_init_mix && !cfg.lock_audio && audio_numel > 0 && audio_init == nullptr) {
        if (err) *err = "H3Sampler::sample: denoise < 1.0 requires non-null audio_init";
        return false;
    }

    const H3TimestepSchedule sched = collect_unique_timesteps(
        sigmas_v, cfg.shift_v, cfg.shift_a, cfg.lock_audio, has_visual_cond, has_audio_cond);
    const int32_t total_steps = static_cast<int32_t>(sched.step_maps.size());

    // Initialize x_0 in native video & audio latent spaces (matches CONST.noise_scaling + ModelSamplingAV).
    const float sv0 = sched.sigmas_v[0];
    if (video_init != nullptr && (1.0f - sv0) != 0.0f) {
        ops.lincomb(video_out, video_noise, sv0, video_init, 1.0f - sv0, video_numel);
    } else {
        ops.lincomb(video_out, video_noise, sv0, nullptr, 0.0f, video_numel);
    }

    if (cfg.lock_audio) {
        ops.copy(audio_out, audio_init, audio_numel);
    } else {
        const float sa0 = sched.sigmas_a[0];
        if (audio_init != nullptr && (1.0f - sa0) != 0.0f) {
            ops.lincomb(audio_out, audio_noise, sa0, audio_init, 1.0f - sa0, audio_numel);
        } else {
            ops.lincomb(audio_out, audio_noise, sa0, nullptr, 0.0f, audio_numel);
        }
    }

    for (int32_t s = 0; s < total_steps; ++s) {
        H3StepContext ctx;
        ctx.step = s;
        ctx.total_steps = total_steps;
        ctx.use_spark = (s >= cfg.dense_steps);
        ctx.spark_topk = cfg.spark_topk;
        ctx.lock_audio = cfg.lock_audio;
        ctx.reuse_kv = cfg.reuse_kv;
        ctx.tmap = sched.step_maps[static_cast<size_t>(s)];

        if (!step_fn(ctx, video_out, audio_out, v_pred_video_scratch, v_pred_audio_scratch, err)) {
            return false;
        }

        const float dt_v = ctx.tmap.sigma_v_next - ctx.tmap.sigma_v;
        ops.lincomb(video_out, video_out, 1.0f, v_pred_video_scratch, dt_v, video_numel);

        if (!cfg.lock_audio && audio_numel > 0) {
            const float dt_a = ctx.tmap.sigma_a_next - ctx.tmap.sigma_a;
            ops.lincomb(audio_out, audio_out, 1.0f, v_pred_audio_scratch, dt_a, audio_numel);
        }
    }

    return true;
}

bool H3Sampler::sample_host(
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
    std::string* err,
    bool has_visual_cond,
    bool has_audio_cond) {
    std::vector<float> v_pred_video(std::max<size_t>(video_numel, 1), 0.0f);
    std::vector<float> v_pred_audio(std::max<size_t>(audio_numel, 1), 0.0f);
    return sample(
        cfg,
        explicit_sigmas_v,
        video_noise,
        video_init,
        video_out,
        v_pred_video.data(),
        video_numel,
        audio_noise,
        audio_init,
        audio_out,
        v_pred_audio.data(),
        audio_numel,
        step_fn,
        err,
        has_visual_cond,
        has_audio_cond,
        H3BufferOps::host_f32());
}

} // namespace r9700::models::h3
