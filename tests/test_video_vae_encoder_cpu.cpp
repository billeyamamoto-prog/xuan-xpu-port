#include "r9700/paths.hpp"
#include "codecs/video_vae/video_vae_encoder_cpu.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

using r9700::video_vae::SpatialPad2D;
using r9700::video_vae::VideoVaeEncoderCpu;
using r9700::video_vae::causal_conv3d_single_frame_f32;
using r9700::video_vae::group_norm_silu_f32;

int32_t reflect_idx_ref(int32_t i, int32_t n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}

bool test_group_norm_silu_analytic() {
    constexpr int32_t C = 64, H = 4, W = 5, G = 32;
    std::vector<float> x(C * H * W), gamma(C), beta(C), out(C * H * W, 0.0f);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.13f * static_cast<float>(i + 1)) * 2.5f;
    for (int32_t c = 0; c < C; ++c) {
        gamma[c] = 0.7f + 0.01f * static_cast<float>(c);
        beta[c] = -0.2f + 0.005f * static_cast<float>(c);
    }
    if (!group_norm_silu_f32(x.data(), gamma.data(), beta.data(), out.data(), C, H, W, G, 1e-6f, true, 4))
        return false;

    const int32_t cpg = C / G;
    const int32_t hw = H * W;
    float max_err = 0.0f;
    for (int32_t g = 0; g < G; ++g) {
        double mean = 0.0, var = 0.0;
        for (int32_t c = 0; c < cpg; ++c)
            for (int32_t i = 0; i < hw; ++i) mean += x[(g * cpg + c) * hw + i];
        mean /= static_cast<double>(cpg * hw);
        for (int32_t c = 0; c < cpg; ++c) {
            for (int32_t i = 0; i < hw; ++i) {
                const double d = x[(g * cpg + c) * hw + i] - mean;
                var += d * d;
            }
        }
        var /= static_cast<double>(cpg * hw);
        const double inv = 1.0 / std::sqrt(var + 1e-6);
        for (int32_t c = 0; c < cpg; ++c) {
            const int32_t ch = g * cpg + c;
            for (int32_t i = 0; i < hw; ++i) {
                const double yn = (x[ch * hw + i] - mean) * inv * gamma[ch] + beta[ch];
                const float ref = static_cast<float>(yn / (1.0 + std::exp(-yn)));
                max_err = std::max(max_err, std::fabs(out[ch * hw + i] - ref));
            }
        }
    }
    std::printf("[PASS] group_norm_silu_f32 max_abs_err = %.3e\n", max_err);
    return max_err < 1e-6f;
}

bool test_causal_conv_and_downsample_analytic() {
    // 1) 3x3x3 CausalConv3d with reflect pad (1,1,1,1), single-frame T=1 -> only last temporal tap kt=2 contributes
    constexpr int32_t Cin = 3, Cout = 5, H = 6, W = 7, kT = 3, kH = 3, kW = 3;
    std::vector<float> x(Cin * H * W), weight(Cout * Cin * kT * kH * kW), bias(Cout), out(Cout * H * W, 0.0f);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::cos(0.19f * static_cast<float>(i)) * 1.3f;
    for (int32_t oc = 0; oc < Cout; ++oc) {
        bias[oc] = -0.15f + 0.07f * static_cast<float>(oc);
        for (int32_t ic = 0; ic < Cin; ++ic) {
            for (int32_t kt = 0; kt < kT; ++kt) {
                for (int32_t kh = 0; kh < kH; ++kh) {
                    for (int32_t kw = 0; kw < kW; ++kw) {
                        const size_t idx = (((static_cast<size_t>(oc) * Cin + ic) * kT + kt) * kH + kh) * kW + kw;
                        // Put huge values in kt=0,1 to prove causal_zero strictly ignores front zero-padded taps
                        weight[idx] = (kt < kT - 1) ? (500.0f * static_cast<float>(kt + 1))
                                                    : (0.05f * std::sin(0.31f * static_cast<float>(idx + 1)));
                    }
                }
            }
        }
    }
    if (!causal_conv3d_single_frame_f32(x.data(), weight.data(), bias.data(), out.data(),
                                        Cin, Cout, H, W, kT, kH, kW, 1, 1, SpatialPad2D{1, 1, 1, 1}, 3))
        return false;

    float max_err_conv = 0.0f;
    for (int32_t oc = 0; oc < Cout; ++oc) {
        for (int32_t oy = 0; oy < H; ++oy) {
            for (int32_t ox = 0; ox < W; ++ox) {
                double acc = bias[oc];
                for (int32_t ic = 0; ic < Cin; ++ic) {
                    for (int32_t kh = 0; kh < kH; ++kh) {
                        const int32_t iy = reflect_idx_ref(oy - 1 + kh, H);
                        for (int32_t kw = 0; kw < kW; ++kw) {
                            const int32_t ix = reflect_idx_ref(ox - 1 + kw, W);
                            const size_t widx = (((static_cast<size_t>(oc) * Cin + ic) * kT + (kT - 1)) * kH + kh) * kW + kw;
                            acc += static_cast<double>(weight[widx]) * static_cast<double>(x[(ic * H + iy) * W + ix]);
                        }
                    }
                }
                max_err_conv = std::max(max_err_conv, std::fabs(out[(oc * H + oy) * W + ox] - static_cast<float>(acc)));
            }
        }
    }

    // 2) Downsample3D: spatial_pad=(0, 1, 0, 1) reflect + stride=2, kT=3
    constexpr int32_t DH = 8, DW = 10, OH = 4, OW = 5;
    std::vector<float> dx(Cin * DH * DW), dout(Cout * OH * OW, 0.0f);
    for (size_t i = 0; i < dx.size(); ++i) dx[i] = std::sin(0.23f * static_cast<float>(i + 3));
    if (!causal_conv3d_single_frame_f32(dx.data(), weight.data(), bias.data(), dout.data(),
                                        Cin, Cout, DH, DW, kT, kH, kW, 2, 2, SpatialPad2D{0, 1, 0, 1}, 2))
        return false;

    float max_err_down = 0.0f;
    for (int32_t oc = 0; oc < Cout; ++oc) {
        for (int32_t oy = 0; oy < OH; ++oy) {
            for (int32_t ox = 0; ox < OW; ++ox) {
                double acc = bias[oc];
                for (int32_t ic = 0; ic < Cin; ++ic) {
                    for (int32_t kh = 0; kh < kH; ++kh) {
                        const int32_t iy = reflect_idx_ref(oy * 2 + kh, DH);
                        for (int32_t kw = 0; kw < kW; ++kw) {
                            const int32_t ix = reflect_idx_ref(ox * 2 + kw, DW);
                            const size_t widx = (((static_cast<size_t>(oc) * Cin + ic) * kT + (kT - 1)) * kH + kh) * kW + kw;
                            acc += static_cast<double>(weight[widx]) * static_cast<double>(dx[(ic * DH + iy) * DW + ix]);
                        }
                    }
                }
                max_err_down = std::max(max_err_down, std::fabs(dout[(oc * OH + oy) * OW + ox] - static_cast<float>(acc)));
            }
        }
    }
    std::printf("[PASS] causal_conv3d err = %.3e, downsample3d err = %.3e\n", max_err_conv, max_err_down);
    return max_err_conv < 1e-6f && max_err_down < 1e-6f;
}

bool test_real_models_and_forward() {
    const std::string paths[2] = {
        (r9700::default_models_dir() + "/vae/minimax_h3_video_vae_fp16.safetensors"),
        (r9700::default_models_dir() + "/vae/minimax_h3_video_vae_int8_convrot.safetensors"),
    };
    std::vector<float> ref_latent;
    for (int m = 0; m < 2; ++m) {
        if (!std::filesystem::exists(paths[m]) && !require_real_models()) {
            std::printf("[SKIP] real Video VAE checkpoint absent: %s\n", paths[m].c_str());
            continue;
        }
        VideoVaeEncoderCpu enc;
        std::string err;
        if (!enc.load(paths[m], &err)) {
            std::fprintf(stderr, "[FAIL] load(%s): %s\n", paths[m].c_str(), err.c_str());
            return false;
        }
        const auto& sc = enc.schema();
        std::printf("[INFO] loaded %s -> in=%d base=%d out=%d z=%d lvls=%d res=%d down=%d quant_conv=%d\n",
                    m == 0 ? "fp16" : "int8_convrot", sc.in_channels, sc.base_channels, sc.out_channels,
                    sc.z_channels, sc.num_levels, sc.total_res_blocks, sc.num_downsamples, int(sc.has_quant_conv));
        if (sc.in_channels != 3 || sc.base_channels != 128 || sc.out_channels != 48 ||
            sc.z_channels != 24 || sc.num_levels != 6 || sc.num_downsamples != 4 ||
            sc.latents_mean.size() != 24 || sc.latents_std.size() != 24)
            return false;

        constexpr int32_t H = 64, W = 64;
        std::vector<float> img(3 * H * W);
        for (int32_t c = 0; c < 3; ++c)
            for (int32_t y = 0; y < H; ++y)
                for (int32_t x = 0; x < W; ++x)
                    img[(c * H + y) * W + x] = std::sin(0.05f * static_cast<float>(x + 1) + 0.07f * static_cast<float>(y + c));

        std::vector<float> lat;
        int32_t oc = 0, oh = 0, ow = 0;
        const auto t0 = std::chrono::steady_clock::now();
        if (!enc.encode_single_frame_f32(img.data(), H, W, lat, oc, oh, ow, 8, &err)) {
            std::fprintf(stderr, "[FAIL] encode(%s): %s\n", paths[m].c_str(), err.c_str());
            return false;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (oc != 24 || oh != 4 || ow != 4 || lat.size() != 24 * 4 * 4 || ms >= 5000.0) return false;
        double l2 = 0.0;
        for (float v : lat) {
            if (!std::isfinite(v)) return false;
            l2 += static_cast<double>(v) * static_cast<double>(v);
        }
        std::printf("[PASS] %s 64x64 -> [1, %d, 1, %d, %d] in %.2f ms (L2=%.4f, z[0]=%.6f)\n",
                    m == 0 ? "fp16" : "int8_convrot", oc, oh, ow, ms, std::sqrt(l2), lat[0]);
        if (m == 0) ref_latent = lat;
        else if (!ref_latent.empty()) {
            float max_diff = 0.0f;
            for (size_t i = 0; i < lat.size(); ++i) max_diff = std::max(max_diff, std::fabs(lat[i] - ref_latent[i]));
            std::printf("[PASS] fp16 vs int8_convrot encoder max_diff = %.3e\n", max_diff);
            if (max_diff > 2e-3f) return false;
        }

        // Negative boundary tests on loaded encoder
        int32_t bc = 0, bh = 0, bw = 0;
        std::vector<float> bad_out;
        if (enc.encode_single_frame_f32(img.data(), 60, 64, bad_out, bc, bh, bw, 4, &err) || err.empty()) return false;
        if (enc.encode_single_frame_f32(img.data(), 0, 64, bad_out, bc, bh, bw, 4, &err) || err.empty()) return false;
        std::vector<float> nan_img = img;
        nan_img[17] = std::numeric_limits<float>::quiet_NaN();
        err.clear();
        if (enc.encode_single_frame_f32(nan_img.data(), H, W, bad_out, bc, bh, bw, 4, &err) || err.empty()) return false;
        std::printf("[PASS] negative boundary checks rejected cleanly (last err: %s)\n", err.c_str());
    }

    // INT4 / AWQ / GPTQ redline rejection
    for (const char* bad_path : {"/tmp/minimax_vae_int4.safetensors", "/tmp/vae_awq_model.safetensors", "/tmp/vae_gptq.safetensors"}) {
        VideoVaeEncoderCpu enc;
        std::string err;
        if (enc.load(bad_path, &err) || err.empty()) return false;
        std::printf("[PASS] rejected %s -> %s\n", bad_path, err.c_str());
    }
    return true;
}

} // namespace

int main() {
    if (!test_group_norm_silu_analytic()) return 1;
    if (!test_causal_conv_and_downsample_analytic()) return 1;
    if (!test_real_models_and_forward()) return 1;
    std::printf("ALL VIDEO_VAE_ENCODER_CPU TESTS PASSED.\n");
    return 0;
}
