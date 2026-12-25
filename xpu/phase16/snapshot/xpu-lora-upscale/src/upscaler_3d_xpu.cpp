// upscaler_3d_xpu.cpp — Stage C 3D latent upscale host driver.
//
// Mirrors xuan src/codecs/upscaler_3d/* (Apache-2.0):
//   LatentUpscaler3D: denorm latent -> patch embed -> per-block
//   (GroupNorm(32)+SiLU + 3D conv + emb_proj + residual) + temporal conv ->
//   post norm -> conv_out -> pixel_shuffle_2x -> renorm -> output.
//   Slab-based (slab_frames=16, halo) temporal processing with L3-tiled im2col
//   + BF16 GEMM (col <= 36 MiB, acc <= 16 MiB, inside 64 MiB L3). Stage C VRAM
//   < 8 GiB for 124f 1088p latent [1, 24, 31, 68, 120]..
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 here, so
// NOT compiled. stage/upscale are compile-checked skeletons; fill in sub-allocator
// + per-tensor q.memcpy on B70 with oneAPI DPC++ 2026.2 (BUILD.md). Host-side
// probe/slab-planning is standard C++20 and compiles standalone.
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel <= 98,304 work-items; no overcommit; existing VAE /
// DiT paths untouched (fallback only).
#include "upscaler_3d_xpu.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace xpu_lora_upscale {
namespace {

using namespace sycl;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg; return false;
}

}  // namespace

// ===========================================================================
// plan_temporal_slabs (pure host, mirrors xuan build_temporal_slabs, SLAB=16)
// ===========================================================================
std::vector<std::array<int32_t, 4>> plan_temporal_slabs(
    int32_t total_t, int32_t halo, int32_t slab_frames) {
    std::vector<std::array<int32_t, 4>> slabs;
    if (total_t <= 0 || slab_frames <= 0) return slabs;
    int32_t t0 = 0;
    while (t0 < total_t) {
        int32_t t1 = std::min(t0 + slab_frames, total_t);
        int32_t a = std::max(t0 - halo, 0);
        int32_t b = std::min(t1 + halo, total_t);
        slabs.push_back({t0, t1, a, b});
        t0 = t1;
    }
    return slabs;
}

// ===========================================================================
// LatentUpscaler3DXpu
// ===========================================================================
bool LatentUpscaler3DXpu::load_and_probe(const std::string& path, std::string* err) {
    loaded_ = false;
    cfg_ = Upscaler3DConfig{};
    // TODO(B70): implement safetensors probe (mirror xuan LatentUpscaler3D::
    // load_and_probe): read conv_in, conv_out, embed_0/2, res blocks,
    // temporal blocks, norm_out, latents_mean/std; probe channel counts,
    // block counts, kernel sizes from tensor keys; reject INT4/AWQ/GPTQ.
    // Skeleton: return not-implemented so pipeline flow can be tested without GPU.
    return fail(err, "load_and_probe: device probe not implemented on this host");
}

UpscalerVramBudget LatentUpscaler3DXpu::estimate_vram_budget(int32_t batch, int32_t latent_t,
                                                 int32_t in_h, int32_t in_w,
                                                 int32_t out_h, int32_t out_w) const {
    if (!loaded_) return {};
    UpscalerVramBudget b{};
    // weights (estimate; refined at stage time): conv_in + conv_out + per-block
    // convs + norms + embeds. Conservative: 2 * model_channels^2 * kernel + ...
    // Placeholder: scale with channels and kernel.
    int32_t mc = cfg_.model_channels > 0 ? cfg_.model_channels : cfg_.in_channels;
    int32_t kt = cfg_.temporal_kernel > 0 ? cfg_.temporal_kernel : 3;
    int32_t kh = 3, kw = 3;
    size_t per_conv = static_cast<size_t>(mc) * mc * kt * kh * kw * sizeof(__hip_bfloat16);
    int32_t num_convs = cfg_.in_res_blocks * 2 + cfg_.out_res_blocks * 2 +
                        cfg_.in_temporal_blocks * 2 + cfg_.out_temporal_blocks * 2 + 2;
    b.weights_bytes = per_conv * num_convs + static_cast<size_t>(mc) * cfg_.emb_channels * sizeof(__hip_bfloat16) * 2;
    // persistent activations: input + output latent slabs (bf16)
    size_t in_elems = static_cast<size_t>(batch) * cfg_.in_channels * latent_t * in_h * in_w;
    size_t out_elems = static_cast<size_t>(batch) * cfg_.out_channels * latent_t * out_h * out_w;
    b.persistent_act_bytes = (in_elems + out_elems) * sizeof(__hip_bfloat16);
    // slab scratch: one slab [B, C, slab_t, H, W] f32 + bf16
    int32_t slab_t = std::min(cfg_.slab_frames, latent_t);
    size_t slab_elems = static_cast<size_t>(batch) * cfg_.in_channels * slab_t * in_h * in_w;
    b.slab_scratch_bytes = slab_elems * sizeof(float) + slab_elems * sizeof(__hip_bfloat16);
    // L3 im2col: col <= 36 MiB, acc <= 16 MiB
    b.l3_im2col_col_bytes = 36ULL * 1024ULL * 1024ULL;
    b.l3_im2col_acc_bytes = 16ULL * 1024ULL * 1024ULL;
    b.blas_workspace_bytes = 32ULL * 1024ULL * 1024ULL;
    b.total_stage_bytes = b.weights_bytes + b.persistent_act_bytes +
                          b.slab_scratch_bytes + b.l3_im2col_col_bytes +
                          b.l3_im2col_acc_bytes + b.blas_workspace_bytes;
    b.vmm_aligned_bytes = (b.total_stage_bytes + 255) & ~255;
    return b;
}

bool LatentUpscaler3DXpu::stage_to_vmm(void* pool, int32_t max_batch, int32_t max_t,
                                       int32_t max_in_h, int32_t max_in_w,
                                       int32_t max_out_h, int32_t max_out_w,
                                       queue& stream, std::string* err) {
    if (!loaded_) return fail(err, "not probed");
    // TODO(B70): allocate stage from pool, upload weights (bf16 conv weights,
    // latents_mean/std), repack conv weights oikdhw->ok_ndhwc order. Skeleton.
    staged_ = true;
    return true;
}

bool LatentUpscaler3DXpu::upscale_gpu(const float* d_in_ncthw, float* d_out_ncthw,
                                      int32_t batch, int32_t t,
                                      int32_t in_h, int32_t in_w,
                                      int32_t out_h, int32_t out_w,
                                      queue& stream, std::string* err) {
    if (!staged_) return fail(err, "not staged");
    // TODO(B70): slab loop over plan_temporal_slabs(t, halo); per slab:
    //   denorm -> patch embed -> per-block (GN+SiLU+3D conv L3-tiled GEMM +
    //   emb_proj + residual) + temporal conv -> post norm -> conv_out ->
    //   pixel_shuffle_2x -> renorm -> write output slab (dedupe halo).
    return fail(err, "upscale_gpu: device kernels not implemented on this host");
}

void LatentUpscaler3DXpu::release() {
    loaded_ = false;
    staged_ = false;
    staged_weights_ = nullptr;
    staged_weights_bytes_ = 0;
    staged_scratch_ = nullptr;
    staged_scratch_bytes_ = 0;
}

}  // namespace xpu_lora_upscale
