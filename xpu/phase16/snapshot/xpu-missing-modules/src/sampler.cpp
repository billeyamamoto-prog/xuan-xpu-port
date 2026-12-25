// sampler.cpp — Euler / res_multistep sampler scheduler implementation.
//
// On-aligns xuan src/models/h3/h3_sampler.cpp and ComfyUI
// ModelSamplingDiscreteFlow / SimpleScheduler / KSampler.
// Dual-clock: video sigma_v and audio sigma_a shift independently
// (shift_v / shift_a), t = 1 - sigma. Euler update:
//   x_next = x + (sigma_next - sigma) * v_pred.
//
// Original code, Apache-2.0. Compiles with any C++20 compiler; no GPU required.
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace xpu_missing {

float SamplerScheduler::time_shift_sigma(float sigma,
                                         float from_shift,
                                         float to_shift) {
    // Matches ComfyUI comfy/ldm/minimax/model.py::time_shift_sigma
    const double denom_from = from_shift + sigma * (1.0 - from_shift);
    if (denom_from == 0.0) return 0.0f;
    const double base = sigma / denom_from;
    const double denom_to = 1.0 + (to_shift - 1.0) * base;
    if (denom_to == 0.0) return 0.0f;
    return static_cast<float>((to_shift * base) / denom_to);
}

std::vector<float> SamplerScheduler::build_discrete_flow_table_1000(
    float shift_v) {
    constexpr int32_t kTimesteps = 1000;
    constexpr float kMultiplier = 1000.0f;
    std::vector<float> table(kTimesteps);
    for (int32_t k = 1; k <= kTimesteps; ++k) {
        const float frac = static_cast<float>(k) / static_cast<float>(kTimesteps);
        const float ts = frac * kMultiplier;
        const float t = ts / kMultiplier;
        table[static_cast<size_t>(k - 1)] = time_shift_sigma(t, shift_v, 1.0f);
    }
    return table;
}

std::vector<float> SamplerScheduler::simple_scheduler_from_table(
    const std::vector<float>& table, int32_t steps) {
    if (steps <= 0 || table.empty()) return {};
    std::vector<float> sigs;
    sigs.reserve(static_cast<size_t>(steps) + 1);
    const double ss = static_cast<double>(table.size()) /
                      static_cast<double>(steps);
    const int32_t n = static_cast<int32_t>(table.size());
    for (int32_t x = 0; x < steps; ++x) {
        const int32_t offset_from_end =
            1 + static_cast<int32_t>(static_cast<double>(x) * ss);
        int32_t idx = n - offset_from_end;
        idx = std::clamp(idx, 0, n - 1);
        sigs.push_back(table[static_cast<size_t>(idx)]);
    }
    sigs.push_back(0.0f);
    return sigs;
}

int32_t SamplerScheduler::find_timestep_index(const std::vector<float>& unique_t,
                                              float val) {
    auto it = std::lower_bound(unique_t.begin(), unique_t.end(), val);
    if (it != unique_t.end() && *it == val) {
        return static_cast<int32_t>(it - unique_t.begin());
    }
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

bool SamplerScheduler::build_schedule(const SamplerConfig& cfg,
                                      std::vector<float>& sigmas_v,
                                      std::vector<float>& sigmas_a,
                                      std::vector<StepTimestepMap>& step_maps,
                                      std::string* err) {
    sigmas_v_.clear();
    sigmas_a_.clear();
    unique_t_.clear();
    step_maps_.clear();

    std::vector<float> table = build_discrete_flow_table_1000(cfg.shift_v);
    // Phase 16: sigmas_v is in/out. If the caller supplied an explicit video
    // sigma schedule, use it; otherwise derive it from the flow table.
    if (!sigmas_v.empty()) {
        sigmas_v_ = sigmas_v;
    } else if (cfg.denoise > 0.9999f) {
        sigmas_v_ = simple_scheduler_from_table(table, cfg.steps);
    } else {
        const int32_t new_steps =
            static_cast<int32_t>(static_cast<float>(cfg.steps) / cfg.denoise);
        if (new_steps <= 0) {
            if (err) *err = "sampler: new_steps <= 0";
            return false;
        }
        const int32_t full_steps = std::max(new_steps, cfg.steps);
        std::vector<float> full_sigmas =
            simple_scheduler_from_table(table, full_steps);
        const size_t tail_len = static_cast<size_t>(cfg.steps) + 1;
        if (full_sigmas.size() <= tail_len) {
            sigmas_v_ = full_sigmas;
        } else {
            sigmas_v_ = std::vector<float>(full_sigmas.end() -
                                               static_cast<std::ptrdiff_t>(tail_len),
                                           full_sigmas.end());
        }
    }
    if (sigmas_v_.size() < 2) {
        if (err) *err = "sampler: sigma schedule must have >= 2 entries";
        return false;
    }

    // audio sigmas via shift
    sigmas_a_.resize(sigmas_v_.size(), 0.0f);
    for (size_t i = 0; i < sigmas_v_.size(); ++i) {
        const double sv = static_cast<double>(sigmas_v_[i]);
        sigmas_a_[i] =
            (sv <= 0.0)
                ? 0.0f
                : static_cast<float>(time_shift_sigma(
                    static_cast<float>(sv), cfg.shift_v, cfg.shift_a));
    }

    // unique timesteps
    unique_t_.clear();
    if (true) {  // has_visual_cond
        unique_t_.push_back(0.999f);  // VISUAL_COND_TIMESTEP
    }
    if (true) {  // has_audio_cond || lock_audio
        unique_t_.push_back(1.0f);  // AUDIO_COND_TIMESTEP
    }
    const int32_t num_steps =
        static_cast<int32_t>(sigmas_v_.size() - 1);
    step_maps_.resize(static_cast<size_t>(num_steps));
    for (int32_t s = 0; s < num_steps; ++s) {
        auto& m = step_maps_[static_cast<size_t>(s)];
        m.step = s;
        m.sigma_v = sigmas_v_[static_cast<size_t>(s)];
        m.sigma_v_next = sigmas_v_[static_cast<size_t>(s + 1)];
        m.sigma_a = sigmas_a_[static_cast<size_t>(s)];
        m.sigma_a_next = sigmas_a_[static_cast<size_t>(s + 1)];

        const float sv_clamped = std::max(m.sigma_v, 1e-6f);
        const float sa_clamped = static_cast<float>(time_shift_sigma(
            sv_clamped, cfg.shift_v, cfg.shift_a));
        m.t_v = 1.0f - sv_clamped;
        m.t_a = cfg.lock_audio ? 1.0f : (1.0f - sa_clamped);
        m.t_vcond = std::max(m.t_v, 0.999f);
        m.t_acond = std::max(m.t_a, 1.0f);

        unique_t_.push_back(m.t_v);
        unique_t_.push_back(m.t_a);
        unique_t_.push_back(m.t_vcond);
        unique_t_.push_back(m.t_acond);
    }
    std::sort(unique_t_.begin(), unique_t_.end());
    unique_t_.erase(std::unique(unique_t_.begin(), unique_t_.end()),
                    unique_t_.end());
    for (auto& m : step_maps_) {
        m.idx_v = find_timestep_index(unique_t_, m.t_v);
        m.idx_a = find_timestep_index(unique_t_, m.t_a);
        m.idx_vcond = find_timestep_index(unique_t_, m.t_vcond);
        m.idx_acond = find_timestep_index(unique_t_, m.t_acond);
    }

    sigmas_v = sigmas_v_;
    sigmas_a = sigmas_a_;
    return true;
}

bool SamplerScheduler::euler_step(float* video_x,
                                  const float* v_pred_video,
                                  size_t video_numel,
                                  float sigma_v,
                                  float sigma_v_next,
                                  float* audio_x,
                                  const float* v_pred_audio,
                                  size_t audio_numel,
                                  float sigma_a,
                                  float sigma_a_next,
                                  bool lock_audio,
                                  std::string* err) {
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
    return true;
}

bool SamplerScheduler::sample(const SamplerConfig& cfg,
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
                              bool has_audio_cond) {
    if (!step_fn) {
        if (err) *err = "sampler: step_fn callback is empty";
        return false;
    }
    if (!video_noise || !video_out || !v_pred_video_scratch) {
        if (err) *err = "sampler: null video buffer pointer";
        return false;
    }
    if (!audio_out || (!cfg.lock_audio &&
                       (!audio_noise || !v_pred_audio_scratch))) {
        if (err) *err = "sampler: null audio buffer pointer";
        return false;
    }
    if (cfg.lock_audio && audio_numel > 0 && audio_init == nullptr) {
        if (err) *err = "sampler: lock_audio=true requires non-null audio_init";
        return false;
    }

    std::vector<float> sigmas_v =
        explicit_sigmas_v.empty()
            ? simple_scheduler_from_table(build_discrete_flow_table_1000(cfg.shift_v),
                                          cfg.steps)
            : explicit_sigmas_v;
    if (sigmas_v.size() < 2) {
        if (err) *err = "sampler: sigma schedule must have >= 2 entries";
        return false;
    }

    const bool need_init_mix = (cfg.denoise < 0.9999f) ||
                               (sigmas_v[0] < 0.9999f);
    if (need_init_mix && video_numel > 0 && video_init == nullptr) {
        if (err) *err = "sampler: denoise < 1.0 requires non-null video_init";
        return false;
    }
    if (need_init_mix && !cfg.lock_audio && audio_numel > 0 &&
        audio_init == nullptr) {
        if (err) *err = "sampler: denoise < 1.0 requires non-null audio_init";
        return false;
    }

    // Build schedule
    std::vector<float> sigmas_a;
    std::vector<StepTimestepMap> step_maps;
    if (!build_schedule(cfg, sigmas_v, sigmas_a, step_maps, err)) {
        return false;
    }

    // Initialize x in native latent spaces
    const float sv0 = sigmas_v[0];
    if (video_init != nullptr && (1.0f - sv0) != 0.0f) {
        for (size_t i = 0; i < video_numel; ++i) {
            video_out[i] =
                video_noise[i] * sv0 + video_init[i] * (1.0f - sv0);
        }
    } else {
        for (size_t i = 0; i < video_numel; ++i) {
            video_out[i] = video_noise[i] * sv0;
        }
    }
    if (cfg.lock_audio) {
        for (size_t i = 0; i < audio_numel; ++i) {
            audio_out[i] = audio_init[i];
        }
    } else {
        const float sa0 = sigmas_a[0];
        if (audio_init != nullptr && (1.0f - sa0) != 0.0f) {
            for (size_t i = 0; i < audio_numel; ++i) {
                audio_out[i] =
                    audio_noise[i] * sa0 + audio_init[i] * (1.0f - sa0);
            }
        } else {
            for (size_t i = 0; i < audio_numel; ++i) {
                audio_out[i] = audio_noise[i] * sa0;
            }
        }
    }

    for (int32_t s = 0; s < static_cast<int32_t>(step_maps.size()); ++s) {
        const auto& m = step_maps[static_cast<size_t>(s)];
        StepTimestepMap ctx = m;
        ctx.step = s;
        if (!step_fn(ctx, false, video_out, audio_out, v_pred_video_scratch,
                     v_pred_audio_scratch, err)) {
            return false;
        }
        const float dt_v = m.sigma_v_next - m.sigma_v;
        for (size_t i = 0; i < video_numel; ++i) {
            video_out[i] += dt_v * v_pred_video_scratch[i];
        }
        if (!cfg.lock_audio && audio_numel > 0) {
            const float dt_a = m.sigma_a_next - m.sigma_a;
            for (size_t i = 0; i < audio_numel; ++i) {
                audio_out[i] += dt_a * v_pred_audio_scratch[i];
            }
        }
    }
    return true;
}

}  // namespace xpu_missing
