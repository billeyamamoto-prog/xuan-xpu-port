#include "r9700/paths.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/safetensors_writer.hpp"
#include "models/h3/h3_cond_io.hpp"
#include "models/h3/h3_sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));        \
            return false;                                                                 \
        }                                                                                 \
    } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                                        \
    do {                                                                                  \
        const double _da = static_cast<double>(a);                                        \
        const double _db = static_cast<double>(b);                                        \
        const double _diff = std::fabs(_da - _db);                                        \
        if (!(_diff < (tol))) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (got %.9g vs %.9g, diff=%.3e)\n",      \
                         __FILE__, __LINE__, (msg), _da, _db, _diff);                     \
            return false;                                                                 \
        }                                                                                 \
    } while (0)

bool test_safetensors_roundtrip() {
    using namespace r9700;
    const std::filesystem::path scratch_dir = r9700::default_scratch_dir("test_sampler_cpu");
    std::error_code ec;
    std::filesystem::create_directories(scratch_dir, ec);
    const std::string tmp_path = (scratch_dir / "tmp_test_roundtrip.safetensors").string();

    const std::vector<float> f32_data = {1.25f, -2.5f, 3.75f, 0.0f, 42.125f};
    const std::vector<uint16_t> bf16_bits = {0x3F80u, 0xC000u, 0x4040u}; // 3 elements = 6 bytes (tests padding)
    const std::vector<uint16_t> f16_bits = {0x3C00u, 0xBC00u, 0x4000u, 0x4200u, 0x0000u};
    const std::vector<int8_t> i8_data = {-128, -1, 0, 1, 7, 42, 127};    // 7 bytes (tests padding)
    const std::vector<uint8_t> u8_data = {'{', '"', 'o', 'k', '"', ':', '1', '}'};
    const std::vector<int32_t> i32_data = {-100, 0, 123456, 7890123};
    const std::vector<double> f64_data = {3.141592653589793, -2.718281828459045, 1e-12};

    SafetensorsWriter writer;
    writer.add_metadata("author", "lane2_cpu_test");
    writer.add_metadata("escaped", "quote:\" slash:\\ newline:\n tab:\t");
    writer.add_metadata("stage", "544p");

    std::string err;
    CHECK(writer.add_tensor("t_f32", DType::F32, {1, 5}, f32_data.data(), false, &err), err.c_str());
    CHECK(writer.add_tensor("t_bf16", DType::BF16, {3}, bf16_bits.data(), true, &err), err.c_str());
    CHECK(writer.add_tensor("t_f16", DType::F16, {5}, f16_bits.data(), false, &err), err.c_str());
    CHECK(writer.add_tensor("t_i8", DType::I8, {7}, i8_data.data(), true, &err), err.c_str());
    CHECK(writer.add_tensor("t_u8", DType::U8, {8}, u8_data.data(), false, &err), err.c_str());
    CHECK(writer.add_tensor("t_i32", DType::I32, {2, 2}, i32_data.data(), false, &err), err.c_str());
    CHECK(writer.add_tensor("t_f64", DType::F64, {3, 1}, f64_data.data(), false, &err), err.c_str());

    CHECK(writer.write_to_file(tmp_path, &err), err.c_str());

    SafetensorsMmap reader;
    CHECK(reader.open(tmp_path, &err), err.c_str());

    const auto& md = reader.metadata();
    CHECK(md.at("author") == "lane2_cpu_test", "metadata author mismatch");
    CHECK(md.at("escaped") == "quote:\" slash:\\ newline:\n tab:\t", "metadata escaped mismatch");
    CHECK(md.at("stage") == "544p", "metadata stage mismatch");

    auto check_raw = [&](const char* key, DType dt, const std::vector<int64_t>& shape, const void* ref, size_t nbytes) {
        if (!reader.has(key)) return false;
        const auto& e = reader.at(key);
        if (e.dtype != dt || e.shape != shape || e.nbytes() != nbytes) return false;
        if ((reinterpret_cast<uintptr_t>(e.host_ptr) % 8u) != 0u) return false;
        return std::memcmp(e.host_ptr, ref, nbytes) == 0;
    };

    CHECK(check_raw("t_f32", DType::F32, {1, 5}, f32_data.data(), f32_data.size() * sizeof(float)), "F32 roundtrip failed");
    CHECK(check_raw("t_bf16", DType::BF16, {3}, bf16_bits.data(), bf16_bits.size() * sizeof(uint16_t)), "BF16 roundtrip failed");
    CHECK(check_raw("t_f16", DType::F16, {5}, f16_bits.data(), f16_bits.size() * sizeof(uint16_t)), "F16 roundtrip failed");
    CHECK(check_raw("t_i8", DType::I8, {7}, i8_data.data(), i8_data.size() * sizeof(int8_t)), "I8 roundtrip failed");
    CHECK(check_raw("t_u8", DType::U8, {8}, u8_data.data(), u8_data.size() * sizeof(uint8_t)), "U8 roundtrip failed");
    CHECK(check_raw("t_i32", DType::I32, {2, 2}, i32_data.data(), i32_data.size() * sizeof(int32_t)), "I32 roundtrip failed");
    CHECK(check_raw("t_f64", DType::F64, {3, 1}, f64_data.data(), f64_data.size() * sizeof(double)), "F64 roundtrip failed");
    CHECK(reader.read_utf8_tensor("t_u8") == "{\"ok\":1}", "read_utf8_tensor mismatch");

    reader.close();
    ::unlink(tmp_path.c_str());
    std::printf("[PASS] test_safetensors_roundtrip\n");
    return true;
}

bool test_schedule_and_timesteps_comfy_parity() {
    using namespace r9700::models::h3;

    // 1. Exact time_shift_sigma(sigma, 12.0, 3.0) reference values from ComfyUI model.py
    struct ShiftRef { double sv; double sa; };
    const ShiftRef shift_refs[] = {
        {1.0,       1.000000000000},
        {0.9991667, 0.996675111888},
        {0.95,      0.826086956522},
        {0.75,      0.428571428571},
        {0.50,      0.200000000000},
        {0.10,      0.027027027027},
    };
    for (const auto& r : shift_refs) {
        const double got = time_shift_sigma(r.sv, 12.0, 3.0);
        CHECK_NEAR(got, r.sa, 1e-9, "time_shift_sigma(12->3) mismatch");
        // Round-trip invertibility 3.0 -> 12.0
        const double back = time_shift_sigma(got, 3.0, 12.0);
        CHECK_NEAR(back, r.sv, 1e-9, "time_shift_sigma inverse mismatch");
    }

    // 2. Exact ComfyUI SimpleScheduler + ModelSamplingDiscreteFlow(shift=12.0) 20-step reference
    const std::vector<float> ref_s20 = {
        1.000000000f, 0.995633185f, 0.990825653f, 0.985507309f, 0.979591846f,
        0.972972989f, 0.965517223f, 0.957055211f, 0.947368383f, 0.936170220f,
        0.923076928f, 0.907562971f, 0.888888896f, 0.865979373f, 0.837209284f,
        0.800000012f, 0.750000000f, 0.679245293f, 0.571428597f, 0.387096792f,
        0.000000000f
    };
    const auto got_s20 = build_simple_sigmas(20, 1.0f, 12.0f);
    CHECK(got_s20.size() == ref_s20.size(), "s20 length mismatch");
    for (size_t i = 0; i < ref_s20.size(); ++i) {
        CHECK_NEAR(got_s20[i], ref_s20[i], 1e-6, "s20 value mismatch vs ComfyUI");
    }

    // 3. Exact ComfyUI 4-step denoise=0.50 reference (int(4/0.5)=8 -> last 5 sigmas)
    const std::vector<float> ref_s4_d05 = {
        0.923076928f, 0.878048778f, 0.800000012f, 0.631578922f, 0.000000000f
    };
    const auto got_s4_d05 = build_simple_sigmas(4, 0.5f, 12.0f);
    CHECK(got_s4_d05.size() == ref_s4_d05.size(), "s4_d05 length mismatch");
    for (size_t i = 0; i < ref_s4_d05.size(); ++i) {
        CHECK_NEAR(got_s4_d05[i], ref_s4_d05[i], 1e-6, "s4_d05 value mismatch vs ComfyUI");
    }

    // 4. collect_unique_timesteps coverage check
    const auto sched20 = collect_unique_timesteps(got_s20, 12.0f, 3.0f, false, true, true);
    CHECK(sched20.step_maps.size() == 20, "sched20 step_maps size != 20");
    CHECK(std::is_sorted(sched20.unique_t.begin(), sched20.unique_t.end()), "unique_t not sorted");

    // Verify VISUAL_COND_TIMESTEP=0.999 and AUDIO_COND_TIMESTEP=1.0 are present
    CHECK(std::find(sched20.unique_t.begin(), sched20.unique_t.end(), VISUAL_COND_TIMESTEP) != sched20.unique_t.end(),
          "VISUAL_COND_TIMESTEP=0.999 missing from unique_t");
    CHECK(std::find(sched20.unique_t.begin(), sched20.unique_t.end(), AUDIO_COND_TIMESTEP) != sched20.unique_t.end(),
          "AUDIO_COND_TIMESTEP=1.0 missing from unique_t");

    for (size_t s = 0; s < sched20.step_maps.size(); ++s) {
        const auto& m = sched20.step_maps[s];
        CHECK(m.idx_v >= 0 && static_cast<size_t>(m.idx_v) < sched20.unique_t.size(), "idx_v out of bounds");
        CHECK(m.idx_a >= 0 && static_cast<size_t>(m.idx_a) < sched20.unique_t.size(), "idx_a out of bounds");
        CHECK(m.idx_vcond >= 0 && static_cast<size_t>(m.idx_vcond) < sched20.unique_t.size(), "idx_vcond out of bounds");
        CHECK(m.idx_acond >= 0 && static_cast<size_t>(m.idx_acond) < sched20.unique_t.size(), "idx_acond out of bounds");
        CHECK_NEAR(sched20.unique_t[static_cast<size_t>(m.idx_v)], 1.0f - std::max(got_s20[s], 1e-6f), 1e-6, "idx_v lookup mismatch");
        const float exp_sa = static_cast<float>(time_shift_sigma(std::max(got_s20[s], 1e-6f), 12.0, 3.0));
        CHECK_NEAR(sched20.unique_t[static_cast<size_t>(m.idx_a)], 1.0f - exp_sa, 1e-6, "idx_a lookup mismatch");
        CHECK_NEAR(sched20.unique_t[static_cast<size_t>(m.idx_vcond)], std::max(m.t_v, VISUAL_COND_TIMESTEP), 1e-6, "idx_vcond mismatch");
        CHECK_NEAR(sched20.unique_t[static_cast<size_t>(m.idx_acond)], std::max(m.t_a, AUDIO_COND_TIMESTEP), 1e-6, "idx_acond mismatch");
    }
    // Exact PyTorch reference count: 40 unique timesteps (t=0.0 at step 0 and t=1/13 at sigma=12/13 are shared across V/A, plus 0.999 and 1.0)
    CHECK(sched20.unique_t.size() == 40, "Expected 40 unique timesteps matching PyTorch reference");

    std::printf("[PASS] test_schedule_and_timesteps_comfy_parity\n");
    return true;
}

bool test_euler_ode_and_model_sampling_av_equivalence() {
    using namespace r9700::models::h3;

    // Part A: Verify algebraic & numerical equivalence between native Dual-Clock Euler and
    // ComfyUI's ModelSamplingAV carried-variable Euler step across 20 steps.
    const auto sigmas_v = build_simple_sigmas(20, 1.0f, 12.0f);
    const double scale = 12.0 / 3.0; // ModelSamplingAV.audio_scale = shift_v / shift_a = 4.0

    float native_v = 1.75f;
    float native_a = -0.85f;
    double carried_y = native_a; // At sigma_v=1.0, carry=1.0 -> y_0 = sigma_v * audio_noise = audio_noise

    for (size_t i = 0; i + 1 < sigmas_v.size(); ++i) {
        const double sv = sigmas_v[i];
        const double sv_next = sigmas_v[i + 1];
        const double sa = (sv <= 0.0) ? 0.0 : time_shift_sigma(sv, 12.0, 3.0);
        const double sa_next = (sv_next <= 0.0) ? 0.0 : time_shift_sigma(sv_next, 12.0, 3.0);

        // ComfyUI forward() unscales carried_y -> audio_in = carried_y * (sa / sv)
        const double carry = sa / sv;
        const double audio_seen_by_comfy = carried_y * carry;
        CHECK_NEAR(audio_seen_by_comfy, native_a, 1e-5, "Native audio state diverges from ComfyUI unscaled audio");

        // Arbitrary state-dependent velocity model v_pred(x, sigma)
        const float v_pred_v = 0.4f * native_v - 0.3f * static_cast<float>(sv);
        const float v_pred_a = -0.6f * native_a + 0.25f * static_cast<float>(sa);

        // ComfyUI carried derivative (model.py lines 734-735):
        // out_carried = (1 - scale) * (y * carry) + (1 + (scale - 1) * sigma_a) * out_native
        const double d_carried = (1.0 - scale) * (carried_y * carry) +
                                 (1.0 + (scale - 1.0) * sa) * static_cast<double>(v_pred_a);
        carried_y += (sv_next - sv) * d_carried;

        // Native Euler step
        euler_step_av(&native_v, &v_pred_v, 1, static_cast<float>(sv), static_cast<float>(sv_next),
                      &native_a, &v_pred_a, 1, static_cast<float>(sa), static_cast<float>(sa_next), false);
    }
    // At sigma_v_end = 0: ComfyUI process_latent_out divides carried_y by audio_scale
    const double comfy_final_audio = carried_y / scale;
    CHECK_NEAR(native_a, comfy_final_audio, 1e-5, "Final native audio != ComfyUI process_latent_out(carried_y)");

    // Part B: Linear ODE dx/dsigma = k * x from sigma=1 -> 0 has closed-form solution x(0) = x(1) * exp(-k).
    // Verify 1st-order convergence through H3Sampler::sample_host.
    const float k_v = 0.7f;
    const float k_a = -0.5f;
    const float x0_v = 2.0f;
    const float x0_a = 1.5f;
    const double exact_v = static_cast<double>(x0_v) * std::exp(-static_cast<double>(k_v));
    const double exact_a = static_cast<double>(x0_a) * std::exp(-static_cast<double>(k_a));

    auto run_ode_with_steps = [&](int32_t n_steps, double& err_v, double& err_a) -> bool {
        H3SampleConfig cfg;
        cfg.steps = n_steps;
        cfg.denoise = 1.0f;
        cfg.shift_v = 3.0f; // smooth grid for uniform-like step shrinking
        cfg.shift_a = 2.0f;
        cfg.dense_steps = 2;

        std::vector<float> uniform_sigmas(static_cast<size_t>(n_steps) + 1);
        for (int32_t i = 0; i <= n_steps; ++i) {
            const double b = 1.0 - static_cast<double>(i) / static_cast<double>(n_steps);
            uniform_sigmas[static_cast<size_t>(i)] = static_cast<float>(time_shift_sigma(b, 1.0, cfg.shift_v));
        }
        uniform_sigmas.back() = 0.0f;

        float out_v = 0.0f;
        float out_a = 0.0f;
        std::string err;
        const bool ok = H3Sampler::sample_host(
            cfg,
            uniform_sigmas,
            &x0_v, nullptr, &out_v, 1,
            &x0_a, nullptr, &out_a, 1,
            [&](const H3StepContext&, const float* vx, const float* ax, float* vpv, float* vpa, std::string*) {
                vpv[0] = k_v * vx[0];
                vpa[0] = k_a * ax[0];
                return true;
            },
            &err);
        if (!ok) return false;
        err_v = std::fabs(static_cast<double>(out_v) - exact_v);
        err_a = std::fabs(static_cast<double>(out_a) - exact_a);
        return true;
    };

    double ev_32 = 0.0, ea_32 = 0.0;
    double ev_256 = 0.0, ea_256 = 0.0;
    double ev_2048 = 0.0, ea_2048 = 0.0;
    CHECK(run_ode_with_steps(32, ev_32, ea_32), "ODE 32 steps failed");
    CHECK(run_ode_with_steps(256, ev_256, ea_256), "ODE 256 steps failed");
    CHECK(run_ode_with_steps(2048, ev_2048, ea_2048), "ODE 2048 steps failed");
    CHECK(ev_256 < ev_32 * 0.2 && ev_2048 < ev_256 * 0.2, "Video Euler ODE did not converge O(dt)");
    CHECK(ea_256 < ea_32 * 0.2 && ea_2048 < ea_256 * 0.2, "Audio Euler ODE did not converge O(dt)");
    CHECK(ev_2048 < 1e-3 && ea_2048 < 1e-3, "Euler ODE 2048-step accuracy check failed");

    std::printf("[PASS] test_euler_ode_and_model_sampling_av_equivalence\n");
    return true;
}

bool test_denoise_half_and_lock_audio() {
    using namespace r9700::models::h3;

    H3SampleConfig cfg;
    cfg.steps = 4;
    cfg.denoise = 0.50f;
    cfg.shift_v = 12.0f;
    cfg.shift_a = 3.0f;
    cfg.dense_steps = 1; // 1 Dense + 3 Spark (matches 1088p pass-2 contract)
    cfg.spark_topk = 0.20f;
    cfg.lock_audio = true;
    cfg.reuse_kv = true;

    const std::vector<float> v_noise = {2.0f, -4.0f, 6.0f, -8.0f};
    const std::vector<float> v_init  = {10.0f, 20.0f, 30.0f, 40.0f};
    const std::vector<float> a_noise = {99.0f, -99.0f, 55.0f, -55.0f};
    const std::vector<float> a_init  = {0.125f, -0.375f, 0.625f, -0.875f};

    std::vector<float> v_out(4, 0.0f);
    std::vector<float> a_out(4, 0.0f);

    const auto expected_sigmas = build_simple_sigmas(4, 0.50f, 12.0f);
    const float sv0 = expected_sigmas[0];

    std::vector<bool> spark_flags;
    int32_t seen_steps = 0;
    std::string err;

    // Constant flow velocity: v_pred_video = (x_noise - x_clean) so exact flow goes back to x_clean = v_init!
    const bool ok = H3Sampler::sample_host(
        cfg,
        {},
        v_noise.data(), v_init.data(), v_out.data(), v_out.size(),
        a_noise.data(), a_init.data(), a_out.data(), a_out.size(),
        [&](const H3StepContext& ctx,
            const float* vx,
            const float* ax,
            float* vpv,
            float* vpa,
            std::string*) -> bool {
            if (seen_steps == 0) {
                for (size_t i = 0; i < 4; ++i) {
                    const float exp_x0 = sv0 * v_noise[i] + (1.0f - sv0) * v_init[i];
                    if (std::fabs(vx[i] - exp_x0) > 1e-6f) return false;
                }
            }
            // Verify audio input passed to DiT is untouched audio_init and t_a == 1.0
            if (std::memcmp(ax, a_init.data(), a_init.size() * sizeof(float)) != 0) {
                return false;
            }
            if (ctx.tmap.t_a != AUDIO_COND_TIMESTEP) {
                return false;
            }
            spark_flags.push_back(ctx.use_spark);
            ++seen_steps;

            for (size_t i = 0; i < 4; ++i) {
                vpv[i] = v_noise[i] - v_init[i];
                vpa[i] = 12345.0f; // Deliberate non-zero velocity: lock_audio must ignore it!
            }
            return true;
        },
        &err);

    CHECK(ok, err.c_str());
    CHECK(seen_steps == 4, "Expected 4 steps");
    CHECK((spark_flags == std::vector<bool>{false, true, true, true}), "Dense/Spark schedule mismatch");

    // Audio output must be bit-identical to audio_init
    CHECK(std::memcmp(a_out.data(), a_init.data(), a_init.size() * sizeof(float)) == 0,
          "lock_audio failed: audio_out was modified!");

    // Video output under exact straight-line velocity v = noise - init recovers v_init at sigma=0
    for (size_t i = 0; i < 4; ++i) {
        CHECK_NEAR(v_out[i], v_init[i], 1e-5, "denoise=0.50 straight-line flow failed to recover v_init");
    }

    std::printf("[PASS] test_denoise_half_and_lock_audio\n");
    return true;
}

bool write_synthetic_cond_in(const std::string& path) {
    using namespace r9700;
    using namespace r9700::models::h3;

    // Small valid layout: L_txt=4, 2 cond_videos (each T=1,H=2,W=2 -> 1 token), audio Ta=3 (6 tokens), video T=2,H=2,W=2 (2 tokens)
    // Total S = 4 + 1 + 1 + 6 + 2 = 14
    constexpr int32_t L_txt = 4;
    constexpr int32_t D_txt = 5120;
    constexpr int32_t S = 14;

    std::vector<uint16_t> text_embeds(static_cast<size_t>(L_txt * D_txt), 0x3F80u);
    std::vector<float> video_noise(1 * 24 * 2 * 2 * 2, 0.25f);
    std::vector<float> video_init(1 * 24 * 2 * 2 * 2, -0.5f);
    std::vector<float> audio_noise(1 * 32 * 2 * 3, 0.1f);
    std::vector<float> audio_init(1 * 32 * 2 * 3, 0.75f);
    std::vector<float> cond_v0(1 * 24 * 1 * 2 * 2, 0.3f);
    std::vector<float> cond_v1(1 * 24 * 1 * 2 * 2, -0.3f);
    std::vector<double> pos_ids(static_cast<size_t>(S * 3), 0.0);
    for (int32_t i = 0; i < S * 3; ++i) pos_ids[static_cast<size_t>(i)] = 0.5 * static_cast<double>(i);

    const std::vector<int32_t> segments = {
        0,  4, 0, 0, // text
        4,  5, 1, 0, // cond_video_0
        5,  6, 1, 1, // cond_video_1
        6, 12, 3, 0, // audio
        12, 14, 4, 0 // video
    };
    const std::vector<float> sigmas = build_simple_sigmas(4, 0.50f, 12.0f);

    SafetensorsWriter w;
    w.add_metadata("seed", "20261215");
    w.add_metadata("steps", "4");
    w.add_metadata("denoise", "0.5");
    w.add_metadata("shift_v", "12.0");
    w.add_metadata("shift_a", "3.0");
    w.add_metadata("dense_steps", "1");
    w.add_metadata("spark_topk", "0.20");
    w.add_metadata("lock_audio", "1");
    w.add_metadata("num_cond_videos", "2");
    w.add_metadata("orig_t", "2");
    w.add_metadata("orig_h", "2");
    w.add_metadata("orig_w", "2");
    w.add_metadata("stage", "1088p");

    std::string err;
    CHECK(w.add_tensor("text_embeds", DType::BF16, {L_txt, D_txt}, text_embeds.data(), false, &err), err.c_str());
    CHECK(w.add_tensor("video_noise", DType::F32, {1, 24, 2, 2, 2}, video_noise.data(), false, &err), err.c_str());
    CHECK(w.add_tensor("video_init", DType::F32, {1, 24, 2, 2, 2}, video_init.data(), false, &err), err.c_str());
    CHECK(w.add_tensor("audio_noise", DType::F32, {1, 32, 2, 3}, audio_noise.data(), false, &err), err.c_str());
    CHECK(w.add_tensor("audio_init", DType::F32, {1, 32, 2, 3}, audio_init.data(), false, &err), err.c_str());
    CHECK(w.add_tensor("cond_video_0", DType::F32, {1, 24, 1, 2, 2}, cond_v0.data(), false, &err), err.c_str());
    CHECK(w.add_tensor("cond_video_1", DType::F32, {1, 24, 1, 2, 2}, cond_v1.data(), false, &err), err.c_str());
    CHECK(w.add_tensor("position_ids", DType::F64, {S, 3}, pos_ids.data(), false, &err), err.c_str());
    CHECK(w.add_tensor("segments", DType::I32, {5, 4}, segments.data(), false, &err), err.c_str());
    CHECK(w.add_tensor("sigmas", DType::F32, {5}, sigmas.data(), false, &err), err.c_str());

    CHECK(w.write_to_file(path, &err), err.c_str());
    return true;
}

bool test_h3_cond_io_package() {
    using namespace r9700;
    using namespace r9700::models::h3;

    const std::filesystem::path scratch_dir = r9700::default_scratch_dir("test_sampler_cpu");
    std::error_code ec;
    std::filesystem::create_directories(scratch_dir, ec);
    const std::string cond_path = (scratch_dir / "tmp_test_cond_in.safetensors").string();
    const std::string out_path = (scratch_dir / "tmp_test_latent_out.safetensors").string();

    CHECK(write_synthetic_cond_in(cond_path), "Failed writing synthetic cond_in");

    H3CondPackage pkg;
    std::string err;
    CHECK(H3CondIO::load_cond_in(cond_path, pkg, &err), err.c_str());

    CHECK(pkg.meta.seed == 20261215, "seed mismatch");
    CHECK(pkg.meta.steps == 4, "steps mismatch");
    CHECK_NEAR(pkg.meta.denoise, 0.5f, 1e-6, "denoise mismatch");
    CHECK(pkg.meta.dense_steps == 1, "dense_steps mismatch");
    CHECK(pkg.meta.lock_audio == true, "lock_audio mismatch");
    CHECK(pkg.meta.num_cond_videos == 2, "num_cond_videos mismatch");
    CHECK(pkg.meta.stage == "1088p", "stage mismatch");
    CHECK(pkg.text_len == 4 && pkg.text_dim == 5120, "text_embeds dims mismatch");
    CHECK(pkg.video_numel == 1 * 24 * 2 * 2 * 2, "video_numel mismatch");
    CHECK(pkg.audio_numel == 1 * 32 * 2 * 3, "audio_numel mismatch");
    CHECK(pkg.video_init != nullptr && pkg.audio_init != nullptr, "init pointers missing");
    CHECK(pkg.cond_videos.size() == 2, "cond_videos size mismatch");
    CHECK(pkg.seq_len == 14 && pkg.segments.size() == 5, "segments/seq_len mismatch");
    CHECK(pkg.sigmas.size() == 5, "sigmas size mismatch");
    CHECK(pkg.has_visual_cond() && !pkg.has_audio_cond(), "cond presence helper mismatch");

    // Test latent_out writing and reading back
    std::vector<float> v_lat(pkg.video_numel, 0.42f);
    std::vector<float> a_lat(pkg.audio_numel, -0.24f);
    H3LatentOutMetadata out_meta;
    out_meta.dit_wall_ms = 142350.5;
    out_meta.adaln_precomp_ms = 312.25;
    out_meta.lora_fold_ms = 1850.0;
    out_meta.peak_vram_mib = 25120.5;
    out_meta.steps = 4;
    out_meta.reuse_kv = true;

    CHECK(H3CondIO::save_latent_out(
              out_path, v_lat.data(), pkg.video_shape, a_lat.data(), pkg.audio_shape, out_meta, &err),
          err.c_str());

    SafetensorsMmap out_st;
    CHECK(out_st.open(out_path, &err), err.c_str());
    CHECK(out_st.has("video_latent") && out_st.has("audio_latent"), "latent_out missing keys");
    CHECK(out_st.at("video_latent").dtype == DType::F32, "video_latent dtype != F32");
    CHECK(out_st.at("audio_latent").dtype == DType::F32, "audio_latent dtype != F32");
    CHECK(std::memcmp(out_st.at("video_latent").host_ptr, v_lat.data(), v_lat.size() * sizeof(float)) == 0,
          "video_latent payload mismatch");
    CHECK(std::memcmp(out_st.at("audio_latent").host_ptr, a_lat.data(), a_lat.size() * sizeof(float)) == 0,
          "audio_latent payload mismatch");
    CHECK(out_st.metadata().at("steps") == "4", "latent_out metadata steps mismatch");
    CHECK(out_st.metadata().at("reuse_kv") == "1", "latent_out metadata reuse_kv mismatch");

    out_st.close();
    pkg.reset();
    ::unlink(out_path.c_str());
    // Keep build/tmp_test_cond_in.safetensors if requested via --keep-cond, else remove
    ::unlink(cond_path.c_str());

    std::printf("[PASS] test_h3_cond_io_package\n");
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--emit-synthetic-cond") == 0) {
        return write_synthetic_cond_in(argv[2]) ? 0 : 1;
    }

    const std::filesystem::path scratch_dir = r9700::default_scratch_dir("test_sampler_cpu");
    struct ScratchGuard {
        std::filesystem::path dir;
        ~ScratchGuard() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } guard{scratch_dir};

    std::printf("=== Running R9700-H3 Lane 2 CPU Unit Tests ===\n");
    if (!test_safetensors_roundtrip()) return 1;
    if (!test_schedule_and_timesteps_comfy_parity()) return 1;
    if (!test_euler_ode_and_model_sampling_av_equivalence()) return 1;
    if (!test_denoise_half_and_lock_audio()) return 1;
    if (!test_h3_cond_io_package()) return 1;
    std::printf("=== ALL 5 LANE 2 CPU UNIT TEST SUITES PASSED ===\n");
    return 0;
}
