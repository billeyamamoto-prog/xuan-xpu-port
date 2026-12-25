// p46_smoke.cpp — phase 46 (item 132) gated real-weights P6DiTBackend smoke.
//
// One process, one handle, minimal latent geometry:
//   text_len=3, latent_t=1, latent_h=4, latent_w=4, audio_t=2
//   S = text 3 + audio 4 + video 4 = 11, M = 2 (t_v, t_a); video rows 4 (96 f),
//   audio rows 4 (32 f).
// Uses the validated p13b fp DiT (libp13bdit.so, exact-bf16 path) through the
// P6DiTRuntime vtable (xpu/phase45/sycl_src/dit_p6_sycl_runtime.cpp compiled
// with -DP6DIT_USE_P13B_FP=1) and P6DiTBackend (xpu-pipeline/src/dit_adapter.cpp);
// the RoPE tables come from the checkpoint rope.inv_freq read by the runtime.
//
// Safety: run under `timeout`; the wrapper script checks dmesg/xpu-smi before
// and after.  Do not run anything else on the GPU concurrently.
#include "dit_adapter.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace xpu_pipeline;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

int main(int argc, char** argv) {
    const char* ckpt = argc > 1 ? argv[1]
        : "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
          "minimax_h3_ref2va_pruned_int8_convrot.safetensors";
    const char* mode = argc > 2 ? argv[2] : "fp";   // fp | dense
    const int32_t TL = 3, T = 1, h = 4, w = 4, AT = 2;
    const size_t video_rows = static_cast<size_t>(T) * (h / 2) * (w / 2);
    const size_t video_numel = video_rows * 96;
    const size_t audio_numel = static_cast<size_t>(32) * 2 * AT;

    P6DiTBackend b;
    std::string err;
    std::printf("[smoke] runtime available=%d\n", (int)b.has_runtime());
    if (!b.has_runtime()) { std::printf("[smoke] FAIL no runtime\n"); return 2; }
    if (!b.probe(ckpt, &err)) {
        std::printf("[smoke] FAIL probe: %s\n", err.c_str());
        return 3;
    }
    std::printf("[smoke] probe ok (plan_device_bytes=%zu, %.2f GiB)\n",
                b.plan_device_bytes(11, 4, 4),
                (double)b.plan_device_bytes(11, 4, 4) / (1024.0 * 1024 * 1024));
    double t0 = now_ms();
    if (!b.stage(nullptr, 0, &err)) {
        std::printf("[smoke] FAIL stage (open/weights): %s\n", err.c_str());
        return 4;
    }
    const double t_stage = now_ms() - t0;
    std::printf("[smoke] stage/open ok in %.1f ms (rope_inv_freq_ok=%d)\n",
                t_stage, (int)b.rope_inv_freq_ok());

    std::vector<float> hidden(video_numel + audio_numel, 0.0f);
    for (size_t i = 0; i < hidden.size(); ++i)
        hidden[i] = 0.01f * static_cast<float>((i % 13) - 6);
    std::vector<float> text(static_cast<size_t>(TL) * 5376, 0.0f);
    for (size_t i = 0; i < text.size(); ++i)
        text[i] = 0.001f * static_cast<float>((i % 17) - 8);
    std::vector<float> out(video_numel + audio_numel, 0.0f);
    std::vector<float> aout(audio_numel, 0.0f);
    DiTForwardArgs a;
    a.hidden = hidden.data(); a.hidden_numel = hidden.size();
    a.out_velocity = out.data(); a.out_velocity_numel = out.size();
    a.out_audio_velocity = aout.data(); a.out_audio_velocity_numel = aout.size();
    a.text_embed = text.data(); a.text_len = TL; a.hidden_size = 5376;
    a.sigma_v = 0.8f; a.sigma_a = 0.6f; a.t_v = 0.2f; a.t_a = 0.4f;
    a.latent_t = T; a.latent_h = h; a.latent_w = w; a.audio_t = AT;

    t0 = now_ms();
    const bool ok = b.forward(a, &err);
    const double t_fwd = now_ms() - t0;
    if (!ok) {
        std::printf("[smoke] FAIL forward: %s\n", err.c_str());
        b.release();
        return 5;
    }
    auto all_finite = [](const std::vector<float>& v) {
        for (float x : v) if (!std::isfinite(x)) return false;
        return true;
    };
    double maxabs = 0.0, sum2 = 0.0;
    for (float x : out) { maxabs = std::fmax(maxabs, std::fabs((double)x)); sum2 += (double)x * x; }
    double amax = 0.0, asum2 = 0.0;
    for (float x : aout) { amax = std::fmax(amax, std::fabs((double)x)); asum2 += (double)x * x; }
    std::printf("[smoke] forward ok in %.1f ms: video[%zu] finite=%d maxabs=%.4e rms=%.4e; "
                "audio[%zu] finite=%d maxabs=%.4e rms=%.4e\n",
                t_fwd, out.size(), (int)all_finite(out), maxabs,
                std::sqrt(sum2 / out.size()), aout.size(), (int)all_finite(aout),
                amax, std::sqrt(asum2 / aout.size()));
    std::printf("[smoke] aout[0..3]=%g %g %g %g out[0..3]=%g %g %g %g\n",
                aout[0], aout[1], aout[2], aout[3], out[0], out[1], out[2], out[3]);
    std::printf("[smoke] rope tables: cos[%zu] sin[%zu] text_cos[%zu] text_rope_uploaded=%d\n",
                b.last_rope_cos().size(), b.last_rope_sin().size(),
                b.last_text_rope_cos().size(), (int)b.last_text_rope_uploaded());
    b.release();
    std::printf("[smoke] done (rc 0)\n");
    return 0;
}
